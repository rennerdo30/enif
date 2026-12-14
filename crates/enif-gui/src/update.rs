//! In-app update checks and verified Windows NSIS self-update handoff.
//!
//! Checks GitHub Releases at most once per day in the background (or on demand when the user
//! clicks "Check for updates"). For installed Windows copies, downloads `enif-<ver>-setup.exe`
//! and `SHA256SUMS.txt`, verifies the SHA-256 digest in memory and again on disk, launches the
//! silent `/S /UPDATE` installer detached, and signals the UI to close cleanly.

#[cfg(windows)]
use std::path::PathBuf;
use std::time::SystemTime;

use enif_core::default_data_dir;
use enif_update::{Candidate, Channel, Version};

#[derive(Debug, Clone)]
pub enum UpdateCheckOutcome {
    Available(Candidate),
    UpToDate,
    Skipped,
    Disabled(String),
}

pub fn current_version() -> Version {
    Version::parse(env!("CARGO_PKG_VERSION")).expect("CARGO_PKG_VERSION is valid semver")
}

pub fn effective_channel() -> Channel {
    let cur = current_version();
    let env_chan = std::env::var("ENIF_UPDATE_CHANNEL").ok();
    Channel::from_setting(env_chan.as_deref(), &cur)
}

/// True when running from the per-user NSIS install directory (`%LOCALAPPDATA%\Programs\enif`).
pub fn is_installed_copy() -> bool {
    #[cfg(windows)]
    {
        let (Ok(exe), Some(local)) = (std::env::current_exe(), std::env::var_os("LOCALAPPDATA"))
        else {
            return false;
        };
        let dir = PathBuf::from(local).join("Programs").join("enif");
        exe.parent().is_some_and(|p| {
            p.to_string_lossy()
                .eq_ignore_ascii_case(&dir.to_string_lossy())
        })
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub async fn check_for_updates(force: bool) -> Result<UpdateCheckOutcome, String> {
    if std::env::var_os("ENIF_NO_UPDATE").is_some() {
        return Ok(if force {
            UpdateCheckOutcome::Disabled("Updates are disabled (ENIF_NO_UPDATE is set).".into())
        } else {
            UpdateCheckOutcome::Skipped
        });
    }
    if !force && cfg!(debug_assertions) {
        return Ok(UpdateCheckOutcome::Skipped);
    }

    let current = current_version();
    let stamp = default_data_dir().join("update-check");
    if !force && !enif_update::due(&stamp, SystemTime::now()) {
        return Ok(UpdateCheckOutcome::Skipped);
    }

    let channel = effective_channel();
    let res = enif_update::check(&current, channel)
        .await
        .map_err(|e| e.to_string());
    // Write timestamp even on network errors so background checks don't retry-storm.
    let _ = enif_update::write_stamp(&stamp, SystemTime::now());

    match res? {
        Some(candidate) => Ok(UpdateCheckOutcome::Available(candidate)),
        None => Ok(UpdateCheckOutcome::UpToDate),
    }
}

pub async fn download_and_launch_installer(candidate: &Candidate) -> Result<(), String> {
    #[cfg(not(windows))]
    {
        let _ = candidate;
        Err(format!(
            "Download Enif {} from {}",
            candidate.version, candidate.release_url
        ))
    }

    #[cfg(windows)]
    {
        if !is_installed_copy() {
            return Err(format!(
                "Portable or dev build — download Enif {} from {}",
                candidate.version, candidate.release_url
            ));
        }

        let setup = enif_update::download_verified(candidate)
            .await
            .map_err(|e| e.to_string())?;
        let expected_hash = enif_update::sha256_hex(&setup);

        let nonce = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("enif-update-{}-{nonce}", std::process::id()));
        tokio::fs::create_dir(&dir)
            .await
            .map_err(|e| format!("Could not create temp update folder: {e}"))?;

        let path = dir.join(enif_update::setup_name(&candidate.version));
        tokio::fs::write(&path, &setup)
            .await
            .map_err(|e| format!("Could not write installer to disk: {e}"))?;

        // Re-verify bytes on disk right before executing.
        let on_disk = tokio::fs::read(&path)
            .await
            .map_err(|e| format!("Could not re-read installer: {e}"))?;
        if enif_update::sha256_hex(&on_disk) != expected_hash {
            return Err("Downloaded installer changed on disk; aborted.".into());
        }

        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        std::process::Command::new(&path)
            .args(["/S", "/UPDATE"])
            .creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP)
            .spawn()
            .map_err(|e| format!("Could not start installer: {e}"))?;

        Ok(())
    }
}

/// Opens a fixed `https://github.com/rennerdo30/enif/...` URL in the default OS browser.
pub fn open_release_url(url: &str) {
    if !url.starts_with("https://github.com/rennerdo30/enif/") {
        return;
    }
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}
