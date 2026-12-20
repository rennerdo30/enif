use std::collections::{HashMap, VecDeque};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use enif_core::{
    AppConfig, BackendPreference, LoadPreset, LocalModel, ModelEngine, MoePlan, estimate_vram_fit,
};
use enif_hw::HardwareSnapshot;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::backend::{
    InferenceBackend, LaunchNote, LaunchSpec, LlamaServerBackend, MlxServerBackend, OnnxBackend,
    SdServerBackend, WhisperServerBackend,
};
use crate::installer::{RuntimeBinary, discover_runtime, discover_runtime_for};

const MAX_SLOT_LOGS: usize = 80;
/// Headroom added to a learned (measured) VRAM size: allocations grow a little under load.
const LEARNED_VRAM_MARGIN_PERCENT: u64 = 5;
const PERCENT: u64 = 100;
/// A new measurement replaces the stored one when it differs by more than this share.
const LEARNED_VRAM_UPDATE_PERCENT: u64 = 2;
/// Cache and buffers of a draft model, as a share of its weights.
const DRAFT_CACHE_PERCENT: u64 = 25;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Measured GPU memory of earlier loads, keyed by model, backend and preset.
#[derive(Default)]
struct LearnedVram {
    sizes: HashMap<String, u64>,
    path: Option<PathBuf>,
}

pub(crate) fn launch_vram(free: u64, limit: Option<u64>) -> u64 {
    limit.map_or(free, |limit| free.min(limit))
}

/// Stable key for a model loaded with a preset on a backend.
///
/// Placement/lifecycle flags (`cuda_device`, `keep_loaded`, `load_on_startup`) are excluded so
/// VRAM measurements stay reusable after auto CUDA placement or pin toggles.
pub(crate) fn learned_key(
    model_id: &str,
    backend: BackendPreference,
    preset: &LoadPreset,
) -> String {
    let mut canonical = preset.clone();
    canonical.cuda_device = None;
    canonical.keep_loaded = false;
    canonical.load_on_startup = false;
    let json = serde_json::to_string(&canonical).unwrap_or_default();
    let mut hash = FNV_OFFSET;
    for byte in json.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    format!("{model_id}|{}|{hash:016x}", backend.short_name())
}

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error(
        "No {0} binary found. Install it in Hardware & Runtime or run `enif runtime install --engine {1}`."
    )]
    EngineNotInstalled(&'static str, &'static str),
    #[error(
        "No `enif` CLI binary found next to the desktop app or on PATH. Keep `enif` alongside `enif-gui` to run ONNX models."
    )]
    OnnxCliMissing,
    #[error(
        "No llama-server binary found. Install a runtime backend in Hardware & Runtime or run `enif runtime install`."
    )]
    RuntimeNotInstalled,
    #[error("Selected CUDA device is unavailable, incompatible or restricted by the host")]
    InvalidDevice,
    #[error("Failed to allocate loopback port: {0}")]
    PortAllocation(std::io::Error),
    #[error("Failed to spawn runtime server: {0}")]
    Spawn(std::io::Error),
    #[error("Model failed to start within timeout: {0}")]
    StartupTimeout(String),
    #[error("Model process exited prematurely ({status}): {detail}")]
    ProcessExited { status: String, detail: String },
    #[error("Model load cancelled: {0}")]
    Cancelled(String),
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
    #[serde(default)]
    pub engine: ModelEngine,
    pub backend: BackendPreference,
    pub preset: LoadPreset,
    #[serde(default)]
    pub moe_plan: Option<MoePlan>,
    /// Settings Enif adjusted on its own for this launch.
    #[serde(default)]
    pub launch_notes: Vec<LaunchNote>,
    pub estimated_vram_bytes: u64,
    /// Per-node local VRAM estimate when known (avoids dividing measured local VRAM by node count).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_estimated_vram_bytes: Option<u64>,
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

    /// True when this slot runs strictly on CPU and occupies neither VRAM nor a GPU slot.
    pub fn is_cpu_only(&self) -> bool {
        self.engine == ModelEngine::Onnx && self.backend == BackendPreference::Cpu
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
    learned: Arc<Mutex<LearnedVram>>,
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
            learned: Arc::default(),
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

    /// Loads remembered VRAM sizes from `path` and saves new measurements there.
    pub fn set_learned_vram_store(&self, path: PathBuf) {
        let sizes = std::fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<HashMap<String, u64>>(&bytes).ok())
            .unwrap_or_default();
        if let Ok(mut learned) = self.learned.lock() {
            learned.sizes = sizes;
            learned.path = Some(path);
        }
    }

    /// GPU memory a model needed the last time it ran with this preset, plus headroom.
    pub fn learned_vram(
        &self,
        model_id: &str,
        backend: BackendPreference,
        preset: &LoadPreset,
    ) -> Option<u64> {
        let key = learned_key(model_id, backend, preset);
        let bytes = self.learned.lock().ok()?.sizes.get(&key).copied()?;
        Some(bytes + bytes * LEARNED_VRAM_MARGIN_PERCENT / PERCENT)
    }

    /// Remembers measured sizes of ready slots (persisted when a store path is set).
    fn learn_vram(&self, slots: &[(String, BackendPreference, LoadPreset, u64)]) {
        let Ok(mut learned) = self.learned.lock() else {
            return;
        };
        let mut changed = false;
        for (model_id, backend, preset, bytes) in slots {
            let key = learned_key(model_id, *backend, preset);
            let old = learned.sizes.get(&key).copied().unwrap_or(0);
            if old.abs_diff(*bytes) * PERCENT > old.max(1) * LEARNED_VRAM_UPDATE_PERCENT {
                learned.sizes.insert(key, *bytes);
                changed = true;
            }
        }
        if changed
            && let Some(path) = learned.path.clone()
            && let Ok(json) = serde_json::to_vec_pretty(&learned.sizes)
            && let Err(err) = std::fs::write(&path, json)
        {
            tracing::warn!(
                "Cannot save learned VRAM sizes to {}: {err}",
                path.display()
            );
        }
    }

    /// Process ids of running model slots.
    pub(crate) async fn exited(&self) -> Vec<(Uuid, bool)> {
        let mut slots = self.slots.write().await;
        slots
            .values_mut()
            .filter_map(|slot| {
                if slot.info.status != SlotStatus::Ready {
                    return None;
                }
                slot.child.as_mut()?.try_wait().ok()??;
                let oom = slot
                    .logs
                    .lock()
                    .is_ok_and(|logs| crate::scheduler::is_oom(&summarize_exit_logs(&logs)));
                Some((slot.info.slot_id, oom))
            })
            .collect()
    }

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
        let mut ready = Vec::new();
        {
            let mut guard = self.slots.write().await;
            for slot in guard.values_mut() {
                slot.info.measured_vram_bytes =
                    slot.info.pid.and_then(|pid| usage.get(&pid).copied());
                if slot.info.status == SlotStatus::Ready
                    && let Some(bytes) = slot.info.measured_vram_bytes.filter(|b| *b > 0)
                {
                    ready.push((
                        slot.info.model_id.clone(),
                        slot.info.backend,
                        slot.info.preset.clone(),
                        bytes,
                    ));
                }
            }
        }
        self.learn_vram(&ready);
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
        self.load_model_with_limit(model, preset, config, hw, None)
            .await
    }

    pub(crate) async fn load_model_with_limit(
        &self,
        model: &LocalModel,
        preset: LoadPreset,
        config: &AppConfig,
        hw: &HardwareSnapshot,
        limit: Option<u64>,
    ) -> Result<LoadedSlotInfo, RuntimeError> {
        self.load_model_with_limit_cancellable(
            model,
            preset,
            config,
            hw,
            limit,
            tokio_util::sync::CancellationToken::new(),
        )
        .await
    }

    pub(crate) async fn load_model_with_limit_cancellable(
        &self,
        model: &LocalModel,
        preset: LoadPreset,
        config: &AppConfig,
        hw: &HardwareSnapshot,
        limit: Option<u64>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<LoadedSlotInfo, RuntimeError> {
        if cancel.is_cancelled() {
            return Err(RuntimeError::Cancelled(model.id.clone()));
        }
        if let Some(existing) = self.get_slot(&model.id).await
            && existing.status == SlotStatus::Ready
        {
            return Ok(existing);
        }

        // Capacity (slot count, VRAM budget, eviction) is enforced by `Scheduler` before this is called.
        let engine = model.engine;
        let runtime = discover_runtime_for(engine, config, hw).ok_or_else(|| match engine {
            ModelEngine::LlamaCpp => RuntimeError::RuntimeNotInstalled,
            ModelEngine::Onnx if crate::installer::resolve_onnx_cli_path().is_none() => {
                RuntimeError::OnnxCliMissing
            }
            ModelEngine::Onnx => RuntimeError::EngineNotInstalled("ONNX Runtime", "onnx"),
            _ => RuntimeError::EngineNotInstalled(engine.binary_name(), engine.short_name()),
        })?;
        let slot_backend =
            if engine == ModelEngine::Onnx && !model.onnx_uses_gpu(&preset, runtime.backend) {
                BackendPreference::Cpu
            } else {
                runtime.backend
            };
        let mut visible = hw.clone();
        if let Some(uuid) = &preset.cuda_device
            && slot_backend != BackendPreference::Cpu
        {
            visible
                .gpus
                .retain(|g| g.details.cuda_uuid.as_ref() == Some(uuid));
            if visible.gpus.len() != 1
                || runtime.backend != BackendPreference::Cuda
                || std::env::var_os("CUDA_VISIBLE_DEVICES").is_some()
            {
                return Err(RuntimeError::InvalidDevice);
            }
        }
        let hw = &visible;
        let available_vram = launch_vram(hw.available_vram_bytes(), limit);
        let gpu_free: Vec<u64> = hw
            .gpus
            .iter()
            .filter(|g| !g.is_integrated)
            .map(|g| g.vram_free_bytes)
            .collect();
        let stats_dir = enif_core::default_data_dir().join("moe-stats");
        let port = allocate_loopback_port()?;
        let spec = match engine {
            ModelEngine::LlamaCpp => LlamaServerBackend::new(runtime.backend)
                .with_gpus(gpu_free)
                .with_capabilities(runtime.capabilities)
                .with_expert_stats_dir(stats_dir.clone())
                .build_launch_spec(model, &preset, port, available_vram, hw.ram_available_bytes),
            ModelEngine::WhisperCpp => WhisperServerBackend::new(runtime.backend)
                .build_launch_spec(model, &preset, port, available_vram, hw.ram_available_bytes),
            ModelEngine::StableDiffusionCpp => SdServerBackend::new(runtime.backend)
                .build_launch_spec(model, &preset, port, available_vram, hw.ram_available_bytes),
            ModelEngine::Onnx => {
                let lib_path = runtime
                    .library_path
                    .clone()
                    .ok_or(RuntimeError::EngineNotInstalled("ONNX Runtime", "onnx"))?;
                OnnxBackend::new(runtime.backend, lib_path).build_launch_spec(
                    model,
                    &preset,
                    port,
                    available_vram,
                    hw.ram_available_bytes,
                )
            }
            ModelEngine::Mlx => {
                let launcher = crate::tools::ensure_mlx_server_launcher(&config.runtime_dir).ok();
                MlxServerBackend::new(runtime.backend, Some(runtime.path.clone()), launcher)
                    .build_launch_spec(model, &preset, port, available_vram, hw.ram_available_bytes)
            }
        };
        if spec.args.iter().any(|a| a == "--moe-expert-stats") {
            let _ = std::fs::create_dir_all(&stats_dir);
        }
        let executable = spec.executable_override.as_deref().unwrap_or(&runtime.path);
        if let Some(summary) = spec.moe_plan.as_ref().and_then(MoePlan::short_summary) {
            tracing::info!(
                "Spawning {} for '{}' on 127.0.0.1:{port} ({:?}, MoE: {summary})",
                executable.display(),
                model.id,
                slot_backend
            );
        } else {
            tracing::info!(
                "Spawning {} for '{}' on 127.0.0.1:{port} ({:?})",
                executable.display(),
                model.id,
                slot_backend
            );
        }

        let mut cmd = Command::new(executable);
        if let Some(uuid) = &preset.cuda_device
            && slot_backend != BackendPreference::Cpu
        {
            cmd.env("CUDA_VISIBLE_DEVICES", uuid);
        }
        cmd.args(&spec.args)
            .env("NO_COLOR", "1")
            .stdin(Stdio::null())
            .stdout(if engine == ModelEngine::Mlx {
                Stdio::piped()
            } else {
                Stdio::null()
            })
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

        if cancel.is_cancelled() {
            return Err(RuntimeError::Cancelled(model.id.clone()));
        }

        crate::child_guard::prepare(&mut cmd);
        let mut child = cmd.spawn().map_err(RuntimeError::Spawn)?;
        crate::child_guard::adopt(&child);
        let pid = child.id();
        let logs = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(MAX_SLOT_LOGS)));

        if let Some(stdout) = child.stdout.take() {
            spawn_log_reader(stdout, Arc::clone(&logs));
        }
        if let Some(stderr) = child.stderr.take() {
            spawn_log_reader(stderr, Arc::clone(&logs));
        }

        let (planned_vram_bytes, vram_breakdown) = slot_vram_plan(
            model,
            &preset,
            slot_backend,
            &spec,
            available_vram,
            hw.ram_available_bytes,
        );
        let learned = self.learned_vram(&model.id, slot_backend, &preset);
        let estimated_vram_bytes = learned.unwrap_or(planned_vram_bytes);
        let dist_nodes = enif_core::vram::distributed_node_count(engine, &preset);
        let local_estimated_vram_bytes = match learned {
            // Measured process VRAM is already local to this machine; never divide by node count.
            Some(local) => Some(local),
            None if dist_nodes > 1 => Some(planned_vram_bytes.div_ceil(u64::from(dist_nodes))),
            None => Some(planned_vram_bytes),
        };

        let now = Utc::now();
        let info = LoadedSlotInfo {
            slot_id: Uuid::new_v4(),
            model_id: model.id.clone(),
            display_name: model.display_name.clone(),
            model_path: model.path.clone(),
            port,
            pid,
            engine,
            backend: slot_backend,
            preset: preset.clone(),
            moe_plan: spec.moe_plan,
            launch_notes: spec.notes,
            estimated_vram_bytes,
            local_estimated_vram_bytes,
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

        // Poll engine health endpoint until ready (up to 180 seconds for very large models).
        let health_url = format!("http://127.0.0.1:{port}{}", spec.health_path);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(180);

        loop {
            if cancel.is_cancelled() {
                let _ = self.terminate_slot(&model.id, true).await;
                return Err(RuntimeError::Cancelled(model.id.clone()));
            }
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
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => {
                        let _ = self.terminate_slot(&model.id, true).await;
                        return Err(RuntimeError::Cancelled(model.id.clone()));
                    }
                    () = tokio::time::sleep(Duration::from_millis(80)) => {}
                }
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

            let health_result = tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    let _ = self.terminate_slot(&model.id, true).await;
                    return Err(RuntimeError::Cancelled(model.id.clone()));
                }
                resp = self.http.get(&health_url).send() => resp,
            };
            if let Ok(resp) = health_result
                && resp.status().is_success()
            {
                if cancel.is_cancelled() {
                    let _ = self.terminate_slot(&model.id, true).await;
                    return Err(RuntimeError::Cancelled(model.id.clone()));
                }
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

            tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    let _ = self.terminate_slot(&model.id, true).await;
                    return Err(RuntimeError::Cancelled(model.id.clone()));
                }
                () = tokio::time::sleep(Duration::from_millis(350)) => {}
            }
        }
    }

    pub async fn unload_model(&self, model_id: &str) -> Result<(), RuntimeError> {
        self.terminate_slot(model_id, false).await
    }

    async fn terminate_slot(&self, model_id: &str, immediate: bool) -> Result<(), RuntimeError> {
        let mut removed = {
            let mut guard = self.slots.write().await;
            guard
                .remove(model_id)
                .ok_or_else(|| RuntimeError::SlotNotFound(model_id.to_string()))?
        };

        if let Some(mut child) = removed.child.take() {
            let graceful_mlx_dist = !immediate
                && removed.info.engine == ModelEngine::Mlx
                && enif_core::vram::distributed_node_count(
                    removed.info.engine,
                    &removed.info.preset,
                ) > 1;
            #[cfg(unix)]
            if graceful_mlx_dist
                && let Some(pid) = child.id()
                && let Ok(raw_pid) = i32::try_from(pid)
            {
                // SAFETY: `raw_pid` is the live PID of our own child process (not yet waited).
                let sent = unsafe { libc::kill(raw_pid, libc::SIGTERM) };
                if sent == 0 {
                    if tokio::time::timeout(Duration::from_secs(2), child.wait())
                        .await
                        .is_ok()
                    {
                        tracing::info!(
                            "Unloaded distributed MLX model slot '{model_id}' gracefully"
                        );
                        return Ok(());
                    }
                    tracing::warn!(
                        "Distributed MLX slot '{model_id}' did not exit after SIGTERM; sending SIGKILL"
                    );
                }
            }
            #[cfg(not(unix))]
            let _ = graceful_mlx_dist;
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
    if backend == BackendPreference::Cpu
        || (model.engine == ModelEngine::Onnx && !model.onnx_uses_gpu(preset, backend))
    {
        return 0;
    }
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
        backend,
        &spec,
        available_vram_bytes,
        available_ram_bytes,
    )
    .0
}

/// Extra GPU memory for a separate MTP draft model when speculative decoding uses one: its weights
/// plus a little for its cache.
fn draft_vram_bytes(model: &LocalModel, speculative: bool) -> u64 {
    if !speculative || model.draft_path.is_none() {
        return 0;
    }
    model.draft_bytes + model.draft_bytes * DRAFT_CACHE_PERCENT / PERCENT
}

/// Planned GPU memory of a slot and what it consists of (MoE offloading keeps experts on the CPU).
fn slot_vram_plan(
    model: &LocalModel,
    preset: &LoadPreset,
    backend: BackendPreference,
    spec: &LaunchSpec,
    available_vram_bytes: u64,
    available_ram_bytes: u64,
) -> (u64, VramBreakdown) {
    if model.engine != ModelEngine::LlamaCpp {
        if backend == BackendPreference::Cpu
            || (model.engine == ModelEngine::Onnx && !model.onnx_uses_gpu(preset, backend))
        {
            return (
                0,
                VramBreakdown {
                    weights_bytes: 0,
                    kv_cache_bytes: 0,
                    compute_bytes: 0,
                },
            );
        }
        let plan = enif_core::estimate_model_vram(
            model,
            preset,
            available_vram_bytes,
            available_ram_bytes,
        );
        return (
            plan.total_required_bytes,
            VramBreakdown {
                weights_bytes: plan.weights_bytes,
                kv_cache_bytes: plan.kv_cache_bytes,
                compute_bytes: plan.compute_overhead_bytes,
            },
        );
    }
    let estimate = estimate_vram_fit(
        model.total_bytes,
        model.metadata.as_ref(),
        preset,
        available_vram_bytes,
        available_ram_bytes,
    );
    let mut total = spec
        .moe_plan
        .as_ref()
        .filter(|p| p.action.is_offloading())
        .map_or(estimate.total_required_bytes, |p| p.estimated_vram_bytes)
        .saturating_add(model.mmproj_bytes)
        .saturating_add(draft_vram_bytes(model, spec.speculative));
    let fixed = estimate
        .kv_cache_bytes
        .saturating_add(estimate.compute_overhead_bytes);
    if let (Some(n), Some(layers)) = (preset.gpu_layers, model.block_count())
        && n < layers
    {
        total = if n == 0 {
            0
        } else {
            fixed.saturating_add(total.saturating_sub(fixed) * u64::from(n) / u64::from(layers))
        };
    }
    let breakdown = VramBreakdown {
        weights_bytes: total.saturating_sub(fixed),
        kv_cache_bytes: estimate.kv_cache_bytes.min(total),
        compute_bytes: estimate
            .compute_overhead_bytes
            .min(total.saturating_sub(estimate.kv_cache_bytes)),
    };
    (total, breakdown)
}

fn spawn_log_reader<R>(stream: R, logs: Arc<Mutex<VecDeque<String>>>)
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut reader = BufReader::new(stream).lines();
        while let Ok(Some(line)) = reader.next_line().await {
            let clean = strip_ansi(&line);
            if clean.trim().is_empty() {
                continue;
            }
            if let Ok(mut q) = logs.lock() {
                if q.len() >= MAX_SLOT_LOGS {
                    q.pop_front();
                }
                q.push_back(clean);
            }
        }
    });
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
            crate::scheduler::is_oom(&low)
                || low.contains("error")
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

    #[test]
    fn learned_key_ignores_cuda_device_keep_loaded_and_load_on_startup() {
        let base = LoadPreset::default();
        let mut modified = base.clone();
        modified.cuda_device = Some("GPU-1234".into());
        modified.keep_loaded = true;
        modified.load_on_startup = true;

        assert_eq!(
            learned_key("model-a", BackendPreference::Cuda, &base),
            learned_key("model-a", BackendPreference::Cuda, &modified),
        );

        let mut other_ctx = base.clone();
        other_ctx.context_length = base.context_length.saturating_mul(2).max(8192);
        assert_ne!(
            learned_key("model-a", BackendPreference::Cuda, &base),
            learned_key("model-a", BackendPreference::Cuda, &other_ctx),
        );
    }

    #[tokio::test]
    async fn load_model_with_limit_cancellable_aborts_immediately_when_precancelled() {
        let manager = RuntimeManager::new();
        let model: LocalModel = serde_json::from_value(serde_json::json!({
            "id": "cancel-test",
            "display_name": "cancel-test",
            "path": "cancel-test.gguf",
            "shard_paths": [],
            "total_bytes": 1024,
        }))
        .unwrap();
        let token = tokio_util::sync::CancellationToken::new();
        token.cancel();
        let res = manager
            .load_model_with_limit_cancellable(
                &model,
                LoadPreset::default(),
                &AppConfig::default(),
                &enif_hw::detect_hardware(),
                None,
                token,
            )
            .await;
        assert!(matches!(res, Err(RuntimeError::Cancelled(id)) if id == "cancel-test"));
    }
}
