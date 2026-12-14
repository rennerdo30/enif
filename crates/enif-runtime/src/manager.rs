use std::collections::{HashMap, VecDeque};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use enif_core::{AppConfig, BackendPreference, LoadPreset, LocalModel, MoePlan, estimate_vram_fit};
use enif_hw::HardwareSnapshot;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::backend::{InferenceBackend, LlamaServerBackend};
use crate::installer::{RuntimeBinary, discover_runtime};

const MAX_SLOT_LOGS: usize = 80;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error(
        "No llama-server binary found. Install a runtime backend in Hardware & Runtime or run `enif runtime install`."
    )]
    RuntimeNotInstalled,
    #[error("Failed to allocate loopback port: {0}")]
    PortAllocation(std::io::Error),
    #[error("Failed to spawn llama-server: {0}")]
    Spawn(std::io::Error),
    #[error("Model failed to start within timeout: {0}")]
    StartupTimeout(String),
    #[error("Model process exited prematurely ({status}): {detail}")]
    ProcessExited { status: String, detail: String },
    #[error("Model not loaded: {0}")]
    SlotNotFound(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotStatus {
    Loading,
    Ready,
    Unloading,
    Error(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedSlotInfo {
    pub slot_id: Uuid,
    pub model_id: String,
    pub display_name: String,
    pub model_path: PathBuf,
    pub port: u16,
    pub pid: Option<u32>,
    pub backend: BackendPreference,
    pub preset: LoadPreset,
    #[serde(default)]
    pub moe_plan: Option<MoePlan>,
    pub estimated_vram_bytes: u64,
    /// What the planned GPU memory consists of.
    #[serde(default)]
    pub vram_breakdown: Option<VramBreakdown>,
    /// GPU memory the `llama-server` process actually uses, when the driver reports it.
    #[serde(default)]
    pub measured_vram_bytes: Option<u64>,
    pub status: SlotStatus,
    pub loaded_at: DateTime<Utc>,
    pub last_used_at: DateTime<Utc>,
    pub requests_served: u64,
    pub recent_logs: Vec<String>,
}

/// Planned GPU memory of a loaded model, by purpose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramBreakdown {
    /// Model weights placed on the GPU.
    pub weights_bytes: u64,
    /// KV cache for the context length and parallel slots.
    pub kv_cache_bytes: u64,
    /// Compute buffers and runtime overhead.
    pub compute_bytes: u64,
}

impl LoadedSlotInfo {
    pub fn upstream_base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

struct ManagedSlot {
    info: LoadedSlotInfo,
    logs: Arc<Mutex<VecDeque<String>>>,
    child: Option<Child>,
}

#[derive(Clone)]
pub struct RuntimeManager {
    slots: Arc<RwLock<HashMap<String, ManagedSlot>>>,
    http: reqwest::Client,
}

impl Default for RuntimeManager {
    fn default() -> Self {
        Self::new()
    }
}

impl RuntimeManager {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(3))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            slots: Arc::new(RwLock::new(HashMap::new())),
            http,
        }
    }

    pub fn discover(&self, config: &AppConfig, hw: &HardwareSnapshot) -> Option<RuntimeBinary> {
        discover_runtime(config, hw)
    }

    pub async fn list_slots(&self) -> Vec<LoadedSlotInfo> {
        let guard = self.slots.read().await;
        let mut list: Vec<LoadedSlotInfo> = guard
            .values()
            .map(|s| {
                let mut info = s.info.clone();
                if let Ok(logs) = s.logs.lock() {
                    info.recent_logs = logs.iter().cloned().collect();
                }
                info
            })
            .collect();
        list.sort_by_key(|a| a.loaded_at);
        list
    }

    pub async fn get_slot(&self, model_id: &str) -> Option<LoadedSlotInfo> {
        let guard = self.slots.read().await;
        guard.get(model_id).map(|s| {
            let mut info = s.info.clone();
            if let Ok(logs) = s.logs.lock() {
                info.recent_logs = logs.iter().cloned().collect();
            }
            info
        })
    }

    pub async fn upstream_url_for(&self, model_id: &str) -> Option<String> {
        let guard = self.slots.read().await;
        guard
            .get(model_id)
            .filter(|s| s.info.status == SlotStatus::Ready)
            .map(|s| s.info.upstream_base_url())
    }

    pub async fn first_ready_model_id(&self) -> Option<String> {
        let guard = self.slots.read().await;
        guard
            .values()
            .find(|s| s.info.status == SlotStatus::Ready)
            .map(|s| s.info.model_id.clone())
    }

    /// Process ids of running model slots.
    pub async fn slot_pids(&self) -> Vec<u32> {
        self.slots
            .read()
            .await
            .values()
            .filter_map(|s| s.info.pid)
            .collect()
    }

    /// Stores measured GPU memory per process id (slots without a reading are cleared).
    pub async fn set_measured_vram(&self, usage: &std::collections::HashMap<u32, u64>) {
        let mut guard = self.slots.write().await;
        for slot in guard.values_mut() {
            slot.info.measured_vram_bytes = slot.info.pid.and_then(|pid| usage.get(&pid).copied());
        }
    }

    pub async fn touch_slot(&self, model_id: &str) {
        let mut guard = self.slots.write().await;
        if let Some(slot) = guard.get_mut(model_id) {
            slot.info.last_used_at = Utc::now();
            slot.info.requests_served = slot.info.requests_served.saturating_add(1);
        }
    }

    pub async fn load_model(
        &self,
        model: &LocalModel,
        preset: LoadPreset,
        config: &AppConfig,
        hw: &HardwareSnapshot,
    ) -> Result<LoadedSlotInfo, RuntimeError> {
        if let Some(existing) = self.get_slot(&model.id).await
            && existing.status == SlotStatus::Ready
        {
            return Ok(existing);
        }

        // Capacity (slot count, VRAM budget, eviction) is enforced by `Scheduler` before this is called.
        let runtime = discover_runtime(config, hw).ok_or(RuntimeError::RuntimeNotInstalled)?;
        let backend_impl = LlamaServerBackend::new(runtime.backend);

        let port = allocate_loopback_port()?;
        let spec = backend_impl.build_launch_spec(
            model,
            &preset,
            port,
            hw.available_vram_bytes(),
            hw.ram_available_bytes,
        );
        if let Some(summary) = spec.moe_plan.as_ref().and_then(MoePlan::short_summary) {
            tracing::info!(
                "Spawning {} for '{}' on 127.0.0.1:{port} ({:?}, MoE: {summary})",
                runtime.path.display(),
                model.id,
                runtime.backend
            );
        } else {
            tracing::info!(
                "Spawning {} for '{}' on 127.0.0.1:{port} ({:?})",
                runtime.path.display(),
                model.id,
                runtime.backend
            );
        }

        let mut cmd = Command::new(&runtime.path);
        cmd.args(&spec.args)
            .env("NO_COLOR", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }

        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        crate::child_guard::prepare(&mut cmd);
        let mut child = cmd.spawn().map_err(RuntimeError::Spawn)?;
        crate::child_guard::adopt(&child);
        let pid = child.id();
        let logs = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(MAX_SLOT_LOGS)));

        if let Some(stderr) = child.stderr.take() {
            let logs_clone = Arc::clone(&logs);
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    let clean = strip_ansi(&line);
                    if clean.trim().is_empty() {
                        continue;
                    }
                    if let Ok(mut q) = logs_clone.lock() {
                        if q.len() >= MAX_SLOT_LOGS {
                            q.pop_front();
                        }
                        q.push_back(clean);
                    }
                }
            });
        }

        let (estimated_vram_bytes, vram_breakdown) = slot_vram_plan(
            model,
            &preset,
            spec.moe_plan.as_ref(),
            hw.available_vram_bytes(),
            hw.ram_available_bytes,
        );

        let now = Utc::now();
        let info = LoadedSlotInfo {
            slot_id: Uuid::new_v4(),
            model_id: model.id.clone(),
            display_name: model.display_name.clone(),
            model_path: model.path.clone(),
            port,
            pid,
            backend: runtime.backend,
            preset: preset.clone(),
            moe_plan: spec.moe_plan,
            estimated_vram_bytes,
            vram_breakdown: Some(vram_breakdown),
            measured_vram_bytes: None,
            status: SlotStatus::Loading,
            loaded_at: now,
            last_used_at: now,
            requests_served: 0,
            recent_logs: Vec::new(),
        };

        {
            let mut guard = self.slots.write().await;
            guard.insert(
                model.id.clone(),
                ManagedSlot {
                    info: info.clone(),
                    logs: Arc::clone(&logs),
                    child: Some(child),
                },
            );
        }

        // Poll `/health` until ready (up to 180 seconds for very large models).
        let health_url = format!("http://127.0.0.1:{port}/health");
        let deadline = tokio::time::Instant::now() + Duration::from_secs(180);

        loop {
            if tokio::time::Instant::now() >= deadline {
                let _ = self.unload_model(&model.id).await;
                return Err(RuntimeError::StartupTimeout(model.id.clone()));
            }

            // Check if process crashed early.
            let exited_status = {
                let mut guard = self.slots.write().await;
                guard
                    .get_mut(&model.id)
                    .and_then(|slot| slot.child.as_mut())
                    .and_then(|child| child.try_wait().ok().flatten())
            };
            if let Some(exit) = exited_status {
                // Allow the stderr reader task a brief moment to flush final crash/error lines.
                tokio::time::sleep(Duration::from_millis(80)).await;
                let mut guard = self.slots.write().await;
                let detail = guard
                    .remove(&model.id)
                    .and_then(|slot| slot.logs.lock().ok().map(|q| summarize_exit_logs(&q)))
                    .unwrap_or_else(|| "no stderr captured".to_string());
                return Err(RuntimeError::ProcessExited {
                    status: exit.to_string(),
                    detail,
                });
            }

            if let Ok(resp) = self.http.get(&health_url).send().await
                && resp.status().is_success()
            {
                let mut guard = self.slots.write().await;
                if let Some(slot) = guard.get_mut(&model.id) {
                    slot.info.status = SlotStatus::Ready;
                    slot.info.last_used_at = Utc::now();
                    let mut ready_info = slot.info.clone();
                    if let Ok(q) = slot.logs.lock() {
                        ready_info.recent_logs = q.iter().cloned().collect();
                    }
                    return Ok(ready_info);
                }
            }

            tokio::time::sleep(Duration::from_millis(350)).await;
        }
    }

    pub async fn unload_model(&self, model_id: &str) -> Result<(), RuntimeError> {
        let mut removed = {
            let mut guard = self.slots.write().await;
            guard
                .remove(model_id)
                .ok_or_else(|| RuntimeError::SlotNotFound(model_id.to_string()))?
        };

        if let Some(mut child) = removed.child.take() {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
        }
        tracing::info!("Unloaded model slot '{model_id}'");
        Ok(())
    }

    pub async fn unload_all(&self) {
        let ids: Vec<String> = {
            let guard = self.slots.read().await;
            guard.keys().cloned().collect()
        };
        for id in ids {
            let _ = self.unload_model(&id).await;
        }
    }
}

/// Estimated VRAM a slot for `model` will occupy with `preset`, given the VRAM/RAM it may use.
/// Used by the scheduler to decide whether a model fits next to the ones already loaded.
pub fn estimate_slot_vram_bytes(
    model: &LocalModel,
    preset: &LoadPreset,
    backend: BackendPreference,
    available_vram_bytes: u64,
    available_ram_bytes: u64,
) -> u64 {
    let spec = LlamaServerBackend::new(backend).build_launch_spec(
        model,
        preset,
        0,
        available_vram_bytes,
        available_ram_bytes,
    );
    slot_vram_plan(
        model,
        preset,
        spec.moe_plan.as_ref(),
        available_vram_bytes,
        available_ram_bytes,
    )
    .0
}

/// Planned GPU memory of a slot and what it consists of (MoE offloading keeps experts on the CPU).
fn slot_vram_plan(
    model: &LocalModel,
    preset: &LoadPreset,
    moe_plan: Option<&MoePlan>,
    available_vram_bytes: u64,
    available_ram_bytes: u64,
) -> (u64, VramBreakdown) {
    let estimate = estimate_vram_fit(
        model.total_bytes,
        model.metadata.as_ref(),
        preset,
        available_vram_bytes,
        available_ram_bytes,
    );
    let total = moe_plan
        .filter(|p| p.action.is_offloading())
        .map_or(estimate.total_required_bytes, |p| p.estimated_vram_bytes);
    let fixed = estimate
        .kv_cache_bytes
        .saturating_add(estimate.compute_overhead_bytes);
    let breakdown = VramBreakdown {
        weights_bytes: total.saturating_sub(fixed),
        kv_cache_bytes: estimate.kv_cache_bytes.min(total),
        compute_bytes: estimate
            .compute_overhead_bytes
            .min(total.saturating_sub(estimate.kv_cache_bytes)),
    };
    (total, breakdown)
}

fn allocate_loopback_port() -> Result<u16, RuntimeError> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(RuntimeError::PortAllocation)?;
    let port = listener
        .local_addr()
        .map_err(RuntimeError::PortAllocation)?
        .port();
    drop(listener);
    Ok(port)
}

fn summarize_exit_logs(logs: &VecDeque<String>) -> String {
    let error_lines: Vec<String> = logs
        .iter()
        .filter(|l| {
            let low = l.to_ascii_lowercase();
            low.contains("error")
                || low.contains("failed")
                || low.contains("fatal")
                || low.contains("out of memory")
                || low.contains("unable to")
                || low.contains("invalid")
                || low.contains("unsupported")
        })
        .cloned()
        .collect();
    let chosen: Vec<String> = if !error_lines.is_empty() {
        error_lines
            .into_iter()
            .rev()
            .take(5)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    } else {
        logs.iter()
            .rev()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    };
    if chosen.is_empty() {
        "no stderr captured".to_string()
    } else {
        chosen.join("\n")
    }
}

/// Strips ANSI CSI/OSC terminal escape codes so captured `llama-server` stderr displays cleanly.
pub fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for ch in chars.by_ref() {
                        if ('@'..='~').contains(&ch) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    while let Some(ch) = chars.next() {
                        if ch == '\x07' || (ch == '\x1b' && chars.peek() == Some(&'\\')) {
                            if ch == '\x1b' {
                                chars.next();
                            }
                            break;
                        }
                    }
                }
                _ => {}
            }
        } else if !c.is_control() || c == '\t' {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_ansi_color_codes_from_llama_logs() {
        let raw = "\x1b[34m0.00.127.294\x1b[0m \x1b[32mI \x1b[0msrv llama_server: initializing";
        assert_eq!(
            strip_ansi(raw),
            "0.00.127.294 I srv llama_server: initializing"
        );
    }
}
