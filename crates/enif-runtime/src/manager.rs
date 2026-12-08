use std::collections::{HashMap, VecDeque};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use enif_core::{AppConfig, BackendPreference, LoadPreset, LocalModel, estimate_vram_fit};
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
    #[error("No llama-server binary found. Install a runtime backend in Hardware & Runtime or run `enif runtime install`.")]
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
    pub estimated_vram_bytes: u64,
    pub status: SlotStatus,
    pub loaded_at: DateTime<Utc>,
    pub last_used_at: DateTime<Utc>,
    pub requests_served: u64,
    pub recent_logs: Vec<String>,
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

        let runtime = discover_runtime(config, hw).ok_or(RuntimeError::RuntimeNotInstalled)?;
        let backend_impl = LlamaServerBackend::new(runtime.backend);

        // Enforce max_loaded_models via LRU eviction.
        let max_slots = config.server.max_loaded_models.max(1);
        loop {
            let evict_id = {
                let guard = self.slots.read().await;
                if guard.len() < max_slots {
                    None
                } else {
                    guard
                        .values()
                        .min_by_key(|s| s.info.last_used_at)
                        .map(|s| s.info.model_id.clone())
                }
            };
            if let Some(id) = evict_id {
                tracing::info!("Evicting LRU model slot '{id}' to respect max_loaded_models={max_slots}");
                let _ = self.unload_model(&id).await;
            } else {
                break;
            }
        }

        let port = allocate_loopback_port()?;
        let args = backend_impl.build_server_args(model, &preset, port);
        tracing::info!(
            "Spawning {} for '{}' on 127.0.0.1:{port} ({:?})",
            runtime.path.display(),
            model.id,
            runtime.backend
        );

        let mut cmd = Command::new(&runtime.path);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().map_err(RuntimeError::Spawn)?;
        let pid = child.id();
        let logs = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(MAX_SLOT_LOGS)));

        if let Some(stderr) = child.stderr.take() {
            let logs_clone = Arc::clone(&logs);
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    if let Ok(mut q) = logs_clone.lock() {
                        if q.len() >= MAX_SLOT_LOGS {
                            q.pop_front();
                        }
                        q.push_back(line);
                    }
                }
            });
        }

        let estimate = estimate_vram_fit(
            model.total_bytes,
            model.metadata.as_ref(),
            &preset,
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
            estimated_vram_bytes: estimate.total_required_bytes,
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
            {
                let mut guard = self.slots.write().await;
                if let Some(slot) = guard.get_mut(&model.id)
                    && let Some(child) = slot.child.as_mut()
                    && let Ok(Some(exit)) = child.try_wait()
                {
                    let detail = slot
                        .logs
                        .lock()
                        .ok()
                        .and_then(|q| q.iter().rev().take(6).cloned().collect::<Vec<_>>().into_iter().rev().reduce(|a, b| format!("{a}\n{b}")))
                        .unwrap_or_else(|| "no stderr captured".to_string());
                    slot.info.status = SlotStatus::Error(format!("Exited: {exit}"));
                    guard.remove(&model.id);
                    return Err(RuntimeError::ProcessExited {
                        status: exit.to_string(),
                        detail,
                    });
                }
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

    /// Spawns a background task that unloads idle model slots whose `last_used_at` exceeds
    /// `idle_ttl_secs` (when `idle_ttl_secs > 0`).
    pub fn spawn_idle_reaper(&self, idle_ttl_secs: Arc<AtomicU64>) -> tokio::task::JoinHandle<()> {
        let manager = self.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(15));
            loop {
                interval.tick().await;
                let ttl = idle_ttl_secs.load(Ordering::Relaxed);
                if ttl == 0 {
                    continue;
                }
                let now = Utc::now();
                let expired: Vec<String> = {
                    let guard = manager.slots.read().await;
                    guard
                        .values()
                        .filter(|s| s.info.status == SlotStatus::Ready)
                        .filter(|s| {
                            let idle = now
                                .signed_duration_since(s.info.last_used_at)
                                .num_seconds();
                            idle >= ttl as i64
                        })
                        .map(|s| s.info.model_id.clone())
                        .collect()
                };
                for model_id in expired {
                    tracing::info!("Idle TTL ({ttl}s) reached for '{model_id}'; unloading to reclaim VRAM");
                    let _ = manager.unload_model(&model_id).await;
                }
            }
        })
    }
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
