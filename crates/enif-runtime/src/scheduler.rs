//! Request scheduler: admits inference requests to loaded model slots, queues requests for
//! models that are not loaded, and swaps models when capacity runs out.
//!
//! Policy:
//! - Requests for a loaded model are admitted immediately and tracked as in-flight leases.
//! - Requests for other models wait in one FIFO queue. The oldest waiting request decides the next
//!   swap ("head of line"), so no model starves.
//! - A model is loaded next to others only if the slot count (`max_loaded_models`) and, when
//!   VRAM-aware scheduling is on, the estimated VRAM budget allow it.
//! - Otherwise victims are picked among loaded models: idle ones first, then those with the fewest
//!   waiting requests, then least recently used. Idle victims are unloaded right away; busy
//!   victims are *drained*: they finish their in-flight requests but admit no new ones, then unload.
//! - Every request already waiting for a model when it finishes loading runs in that load (even
//!   if a request for another model is older), so a swap is never wasted on a single request.
//!   Requests arriving later queue normally, so no model starves.
//! - Concurrent requests for the same unloaded model share one load.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use enif_core::{AppConfig, LoadPreset, LocalModel};
mod background;
mod learning;
use background::Purpose;
mod recovery;
use enif_hw::HardwareSnapshot;
pub use learning::{Placement, Profile};
pub(crate) use recovery::is_oom;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::installer::discover_runtime_for;
use crate::manager::{LoadedSlotInfo, RuntimeError, RuntimeManager, estimate_slot_vram_bytes};

/// Share of total GPU memory the scheduler may plan with; the rest is left for the driver,
/// compute buffers and other processes.
const VRAM_BUDGET_PERCENT: u64 = 95;
const PERCENT: u64 = 100;
const IDLE_REAPER_INTERVAL: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, Error)]
pub enum ScheduleError {
    #[error("The model queue is full ({0} requests waiting); retry later")]
    QueueFull(usize),
    #[error("Timed out after {secs}s waiting for model '{model_id}' to load")]
    QueueTimeout { secs: u64, model_id: String },
    #[error("{0}")]
    LoadFailed(String),
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum RequestPriority {
    Low = 0,
    #[default]
    Normal = 1,
    High = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelPhase {
    Loading,
    Ready,
    /// Finishing in-flight requests before it is unloaded for a waiting model.
    Draining,
    Unloading,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduledModel {
    #[serde(default)]
    pub placement: Placement,
    pub model_id: String,
    pub phase: ModelPhase,
    pub in_flight: usize,
    pub vram_bytes: u64,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub cpu_only: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedRequest {
    pub model_id: String,
    pub waiting_ms: u64,
    #[serde(default)]
    pub position: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_wait_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SchedulerSnapshot {
    pub models: Vec<ScheduledModel>,
    pub queue: Vec<QueuedRequest>,
    pub vram_budget_bytes: Option<u64>,
    pub max_loaded_models: usize,
}

/// Returns a fresh hardware snapshot right before a model is loaded, so the launch plan sees
/// the VRAM that evicted models just released.
pub type HardwareProbe = Arc<dyn Fn() -> HardwareSnapshot + Send + Sync>;

#[derive(Clone, Copy)]
struct Limits {
    max_loaded: usize,
    vram_budget: Option<u64>,
    max_queue: usize,
    max_queue_per_client: Option<usize>,
    queue_timeout: Duration,
}

fn reserve(total: u64, cfg: &AppConfig) -> u64 {
    (total / 20).max(u64::from(cfg.server.reserve_mib_per_gpu) * 1_048_576)
}

/// Local-node VRAM reservation for a model load. For distributed serving (`--rpc` or
/// `mlx_distributed`), uses `local_vram_required_bytes` so admission checks the local GPU's share.
fn planned_local_vram_bytes(
    model: &LocalModel,
    preset: &LoadPreset,
    backend: enif_core::BackendPreference,
    available_vram_bytes: u64,
    available_ram_bytes: u64,
) -> u64 {
    if backend == enif_core::BackendPreference::Cpu {
        return 0;
    }
    if enif_core::vram::distributed_node_count(model.engine, preset) > 1 {
        let estimate = enif_core::estimate_model_vram(
            model,
            preset,
            available_vram_bytes,
            available_ram_bytes,
        );
        return estimate
            .local_vram_required_bytes
            .unwrap_or(estimate.total_required_bytes);
    }
    estimate_slot_vram_bytes(
        model,
        preset,
        backend,
        available_vram_bytes,
        available_ram_bytes,
    )
}

impl Limits {
    fn from_config(config: &AppConfig, hw: &HardwareSnapshot) -> Self {
        let total_vram = hw.total_vram_bytes();
        Self {
            max_loaded: config.server.max_loaded_models.max(1),
            vram_budget: (config.server.vram_aware_scheduling && total_vram > 0).then(|| {
                total_vram
                    .saturating_sub(
                        hw.gpus
                            .iter()
                            .filter(|g| !g.is_integrated)
                            .map(|g| reserve(g.vram_total_bytes, config))
                            .sum::<u64>(),
                    )
                    .min(total_vram / PERCENT * VRAM_BUDGET_PERCENT)
            }),
            max_queue: config.server.max_queue_length.max(1),
            max_queue_per_client: config.server.max_queue_per_client,
            queue_timeout: Duration::from_secs(config.server.queue_timeout_secs.max(1)),
        }
    }

    fn effective_per_client_cap(&self) -> Option<usize> {
        match self.max_queue_per_client {
            Some(0) => None,
            Some(cap) => Some(cap),
            None => Some(self.max_queue.max(2) / 2),
        }
    }

    fn slot_limit(&self, pinned: usize) -> usize {
        self.max_loaded.max(pinned.saturating_add(1))
    }

    fn fits(&self, active: usize, pinned: usize, used_vram: u64, needed_vram: u64) -> bool {
        // Pinned utility models (e.g. Whisper STT, embeddings) never starve on-demand slots on
        // count alone, while their VRAM still counts toward the shared GPU budget.
        let max_slots = self.slot_limit(pinned);
        if active + 1 > max_slots {
            return false;
        }
        match self.vram_budget {
            // Only a truly empty GPU may use the legacy oversized-model exception.
            Some(budget) => active == 0 || used_vram.saturating_add(needed_vram) <= budget,
            None => true,
        }
    }
}

struct ModelEntry {
    purpose: Purpose,
    placement: Placement,
    slot: Option<uuid::Uuid>,
    key: String,
    oom: bool,
    recovery: Option<(LocalModel, LoadPreset, enif_core::BackendPreference)>,
    device: Option<String>,
    task: &'static str,
    phase: ModelPhase,
    generation: u64,
    in_flight: usize,
    vram_bytes: u64,
    pinned: bool,
    /// CPU-only engine (ONNX): takes no GPU model slot and is never a swap victim for one.
    cpu_only: bool,
    upstream: Option<String>,
    last_used: Instant,
    load_started: Option<Instant>,
    cancel: CancellationToken,
    /// Requests that were already waiting when this model became ready. While any of them is
    /// still queued the model is not a swap victim, so one load serves the whole batch.
    batch: HashSet<u64>,
    /// Unloaded as soon as its running requests finish; admits no new ones until then.
    retiring: bool,
    /// The preset this load was requested with, before it was adapted to the free memory.
    requested: Option<LoadPreset>,
}

#[derive(Clone)]
struct LoadRequest {
    purpose: Purpose,
    reason: String,
    launch_limit: Option<u64>,
    backend: enif_core::BackendPreference,
    model: LocalModel,
    preset: LoadPreset,
    config: AppConfig,
    hw: HardwareSnapshot,
    vram_bytes: u64,
}

impl LoadRequest {
    /// True when this request runs strictly on CPU and occupies neither VRAM nor a GPU slot
    /// (CPU-only ONNX families such as tiny-voca, or GPU-capable ONNX models forced to CPU or
    /// running on a CPU-only ONNX Runtime).
    fn is_cpu_only(&self) -> bool {
        self.model.engine == enif_core::ModelEngine::Onnx
            && !self.model.onnx_uses_gpu(&self.preset, self.backend)
    }

    // Recompute against non-evictable memory. Never mutate the saved preset.
    fn adapt(&mut self, st: &State) -> Result<(), String> {
        let excluded = HashSet::new();
        self.adapt_excluding(st, &excluded)
    }

    fn adapt_excluding(
        &mut self,
        st: &State,
        excluded_devices: &HashSet<String>,
    ) -> Result<(), String> {
        if self.is_cpu_only() {
            // Runs on the CPU: no GPU placement, no VRAM, whatever GPU the preset names.
            self.preset.cuda_device = None;
            self.vram_bytes = 0;
            self.reason = "CPU".into();
            return Ok(());
        }
        self.reason = if self.preset.cuda_device.is_some() {
            "Preset GPU"
        } else if self.backend == enif_core::BackendPreference::Cpu {
            "CPU"
        } else {
            "Runtime placement"
        }
        .into();
        let Some(budget) = st.limits.vram_budget else {
            return Ok(());
        };
        let pinned: u64 = st
            .models
            .values()
            .filter(|m| m.pinned)
            .map(|m| m.vram_bytes)
            .sum();
        let mut room = budget.saturating_sub(pinned);
        let fallback = self.cost(st, self.preset.cuda_device.as_deref()).0;
        let manual = self.preset.cuda_device.as_ref();
        let cuda = self.backend == enif_core::BackendPreference::Cuda
            && std::env::var_os("CUDA_VISIBLE_DEVICES").is_none();
        if manual.is_some() && !cuda {
            return Err("Selected CUDA device is unavailable or restricted by the host".into());
        }
        if cuda
            && (manual.is_some()
                || (self.preset.tensor_split.is_none()
                    && self.preset.extra_args.is_empty()
                    && self.vram_bytes > 0))
        {
            let devices: Vec<_> = self
                .hw
                .gpus
                .iter()
                .filter_map(|g| {
                    let id = g.details.cuda_uuid.as_ref()?;
                    if manual.is_some_and(|m| m != id) {
                        return None;
                    }
                    if manual.is_none() && excluded_devices.contains(id) {
                        return None;
                    }
                    let cap = g
                        .vram_total_bytes
                        .saturating_sub(reserve(g.vram_total_bytes, &self.config));
                    let mut fixed = 0;
                    let mut held = 0;
                    for m in st.models.values().filter(|m| m.device.as_ref() == Some(id)) {
                        held += m.vram_bytes;
                        if m.pinned {
                            fixed += m.vram_bytes;
                        }
                    }
                    Some((
                        id,
                        cap.saturating_sub(fixed),
                        cap.saturating_sub(held).min(g.vram_free_bytes),
                        self.cost(st, Some(id)),
                    ))
                })
                .collect();
            if manual.is_some() && devices.is_empty() {
                return Err("Selected GPU is no longer present".into());
            }
            let single = self.model.engine != enif_core::ModelEngine::LlamaCpp || manual.is_some();
            let candidates = || {
                devices
                    .iter()
                    .filter(|(_, _, free, (bytes, _))| *free >= *bytes && *bytes <= room)
            };
            let compare =
                candidates().count() > 1 && candidates().all(|(_, _, _, (_, time))| time.is_some());
            if let Some((id, cap, _, (bytes, _))) = candidates()
                .min_by_key(|(_, _, free, (_, time))| {
                    if compare {
                        time.unwrap_or_default()
                    } else {
                        *free
                    }
                })
                .or_else(|| {
                    single
                        .then(|| devices.iter().max_by_key(|(_, cap, _, _)| *cap))
                        .flatten()
                })
            {
                if manual.is_none() {
                    self.reason = if compare { "Learned speed" } else { "Best fit" }.into();
                }
                self.vram_bytes = *bytes;
                room = room.min(*cap);
                self.preset.cuda_device = Some((*id).clone());
            }
        }
        if self.preset.cuda_device.is_none() {
            self.vram_bytes = fallback;
        }
        if self.vram_bytes <= room {
            return Ok(());
        }
        let distributed =
            enif_core::vram::distributed_node_count(self.model.engine, &self.preset) > 1;
        if distributed {
            let fit = enif_core::estimate_model_vram(
                &self.model,
                &self.preset,
                room,
                self.hw.ram_available_bytes,
            );
            if self.model.engine == enif_core::ModelEngine::LlamaCpp
                && self.preset.gpu_layers.is_none()
                && self.preset.extra_args.is_empty()
                && self.model.block_count().is_some()
                && fit.moe_plan.is_none()
                && fit.fit == enif_core::VramFitLevel::PartialOffload
            {
                self.preset.gpu_layers = fit.recommended_gpu_layers;
            }
            self.vram_bytes = fit
                .local_vram_required_bytes
                .unwrap_or(fit.total_required_bytes);
        } else if self.model.engine == enif_core::ModelEngine::LlamaCpp
            && self.preset.gpu_layers.is_none()
            && self.preset.extra_args.is_empty()
        {
            let fit = enif_core::estimate_model_vram(
                &self.model,
                &self.preset,
                room,
                self.hw.ram_available_bytes,
            );
            if self.model.block_count().is_some()
                && fit.moe_plan.is_none()
                && fit.fit == enif_core::VramFitLevel::PartialOffload
            {
                self.preset.gpu_layers = fit.recommended_gpu_layers;
            }
            if self.model.metadata.is_some() {
                self.vram_bytes = estimate_slot_vram_bytes(
                    &self.model,
                    &self.preset,
                    self.backend,
                    room,
                    self.hw.ram_available_bytes,
                );
            }
        }
        if self.vram_bytes > room
            && (pinned > 0
                || self.preset.cuda_device.is_some()
                || self.config.server.reserve_mib_per_gpu > 0)
        {
            return Err(format!(
                "{} requires {} MiB, {} MiB available after reservations ({} MiB pinned). Reduce context or GPU layers, or unpin a model.",
                self.model.id,
                self.vram_bytes >> 20,
                room >> 20,
                pinned >> 20
            ));
        }
        Ok(())
    }
}

struct Ticket {
    id: u64,
    model_id: String,
    enqueued: Instant,
    priority: RequestPriority,
    client_key: Option<String>,
    request: LoadRequest,
    failure: Option<String>,
}

type SchedulingEvent = (u64, String, String);
impl State {
    fn record(&mut self, id: &str, detail: impl Into<String>) {
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        self.history
            .push_front((time, id.to_owned(), detail.into()));
        self.history.truncate(100);
    }

    /// Cleans up after a load that ended with `err` instead of a running engine. Requests that
    /// asked for the settings that failed get the error; all others stay queued and are planned
    /// again. A cancelled load fails nobody: whoever cancels on purpose does that itself.
    fn load_ended(&mut self, model_id: &str, generation: u64, err: &RuntimeError) {
        let current = self
            .models
            .get(model_id)
            .is_some_and(|e| e.generation == generation);
        let attempted = if current {
            self.models.remove(model_id).and_then(|e| e.requested)
        } else {
            None
        };
        if matches!(err, RuntimeError::Cancelled(_)) {
            tracing::info!("Loading '{model_id}' cancelled");
            return;
        }
        tracing::warn!("Loading '{model_id}' failed: {err}");
        self.record(model_id, "Startup failed, see runtime log");
        let message = err.to_string();
        for ticket in self.queue.iter_mut().filter(|t| t.model_id == model_id) {
            if attempted
                .as_ref()
                .is_none_or(|preset| ticket.request.preset == *preset)
            {
                ticket.failure.get_or_insert_with(|| message.clone());
            }
        }
    }

    fn active_load_eta_ms(&self, now: Instant) -> Option<u64> {
        self.models
            .values()
            .filter(|e| e.phase == ModelPhase::Loading)
            .filter_map(|e| {
                let load_ms = e.placement.profile.load_ms;
                if load_ms == 0 {
                    return None;
                }
                let elapsed_ms = e.load_started.map_or(0, |s| {
                    u64::try_from(now.duration_since(s).as_millis()).unwrap_or(u64::MAX)
                });
                Some(load_ms.saturating_sub(elapsed_ms))
            })
            .max()
    }

    fn learned_load_ms(&self, req: &LoadRequest) -> Option<u64> {
        let key = req.key(req.preset.cuda_device.as_deref());
        self.knowledge
            .profiles
            .get(&key)
            .map(|p| p.load_ms)
            .filter(|&ms| ms > 0)
            .or_else(|| {
                if req.preset.cuda_device.is_none() {
                    let prefix = format!(
                        "{}|",
                        crate::manager::learned_key(&req.model.id, req.backend, &req.preset)
                    );
                    self.knowledge
                        .profiles
                        .iter()
                        .find(|(k, p)| k.starts_with(&prefix) && p.load_ms > 0)
                        .map(|(_, p)| p.load_ms)
                } else {
                    None
                }
            })
    }
}
struct State {
    knowledge: learning::Knowledge,
    retries: HashMap<String, VecDeque<Instant>>,
    closing: bool,
    deferred: HashMap<String, Instant>,
    history: VecDeque<SchedulingEvent>,
    models: HashMap<String, ModelEntry>,
    queue: VecDeque<Ticket>,
    next_id: u64,
    limits: Limits,
    /// Requests admitted to any model since startup (idle checks excluded).
    admitted: u64,
}

enum Action {
    Load {
        model_id: String,
        generation: u64,
        request: Box<LoadRequest>,
        cancel: CancellationToken,
    },
    Unload {
        model_id: String,
        generation: u64,
    },
}

struct Inner {
    writer: Mutex<()>,
    runtime: RuntimeManager,
    state: Mutex<State>,
    notify: Notify,
    hardware_probe: Mutex<Option<HardwareProbe>>,
}

#[derive(Clone)]
pub struct Scheduler {
    inner: Arc<Inner>,
}

/// Removes a queued ticket when its request stops waiting for any reason, including the request
/// future being dropped because the client disconnected.
struct TicketGuard {
    inner: Arc<Inner>,
    id: Option<u64>,
}

impl Drop for TicketGuard {
    fn drop(&mut self) {
        let Some(id) = self.id.take() else {
            return;
        };
        {
            let mut st = self.inner.lock();
            if let Some(pos) = st.queue.iter().position(|t| t.id == id)
                && let Some(ticket) = st.queue.remove(pos)
            {
                let still_waiting = st.queue.iter().any(|t| t.model_id == ticket.model_id);
                if !still_waiting
                    && let Some(entry) = st.models.get_mut(&ticket.model_id)
                    && entry.phase == ModelPhase::Loading
                    && entry.purpose == Purpose::User
                {
                    tracing::info!(
                        "Last waiter abandoned loading model '{}'; cancelling load",
                        ticket.model_id
                    );
                    entry.cancel.cancel();
                    entry.phase = ModelPhase::Unloading;
                    entry.load_started = None;
                    let model_id = ticket.model_id;
                    st.record(&model_id, "Cancelled: last waiter disconnected");
                }
            }
        }
        if tokio::runtime::Handle::try_current().is_ok() {
            self.inner.plan_and_notify();
        }
    }
}

/// Puts a model back into service when [`Scheduler::unload_when_idle`] ends without unloading it.
struct RetireGuard<'a> {
    inner: &'a Arc<Inner>,
    model_id: &'a str,
}

impl Drop for RetireGuard<'_> {
    fn drop(&mut self) {
        {
            let mut st = self.inner.lock();
            let Some(entry) = st.models.get_mut(self.model_id).filter(|e| {
                e.retiring && matches!(e.phase, ModelPhase::Ready | ModelPhase::Draining)
            }) else {
                return;
            };
            entry.retiring = false;
            entry.phase = ModelPhase::Ready;
        }
        if tokio::runtime::Handle::try_current().is_ok() {
            self.inner.plan_and_notify();
        }
    }
}

/// Admission of one request to a loaded model. The slot counts as busy until the lease drops;
/// keep it alive for the whole request, including streamed responses.
pub struct Lease {
    probe: bool,
    task: &'static str,
    inner: Arc<Inner>,
    model_id: String,
    generation: u64,
    upstream: String,
}

impl Lease {
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn task(&self) -> &str {
        self.task
    }
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn upstream_base_url(&self) -> &str {
        &self.upstream
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        {
            let mut st = self.inner.lock();
            if let Some(entry) = st.models.get_mut(&self.model_id)
                && entry.generation == self.generation
            {
                entry.in_flight = entry.in_flight.saturating_sub(1);
                if !self.probe {
                    entry.last_used = Instant::now();
                }
            }
        }
        if tokio::runtime::Handle::try_current().is_ok() {
            self.inner.plan_and_notify();
        }
    }
}

impl Scheduler {
    pub fn new(runtime: RuntimeManager) -> Self {
        let defaults = AppConfig::default();
        Self {
            inner: Arc::new(Inner {
                runtime,
                writer: Mutex::new(()),
                state: Mutex::new(State {
                    knowledge: Default::default(),
                    retries: Default::default(),
                    closing: false,
                    deferred: HashMap::new(),
                    history: VecDeque::new(),
                    models: HashMap::new(),
                    queue: VecDeque::new(),
                    next_id: 1,
                    admitted: 0,
                    limits: Limits {
                        max_loaded: defaults.server.max_loaded_models,
                        vram_budget: None,
                        max_queue: defaults.server.max_queue_length,
                        max_queue_per_client: defaults.server.max_queue_per_client,
                        queue_timeout: Duration::from_secs(defaults.server.queue_timeout_secs),
                    },
                }),
                notify: Notify::new(),
                hardware_probe: Mutex::new(None),
            }),
        }
    }

    pub fn configure(&self, config: &AppConfig, hw: &HardwareSnapshot) {
        self.inner.lock().limits = Limits::from_config(config, hw);
    }

    pub fn history(&self) -> Vec<SchedulingEvent> {
        self.inner.lock().history.iter().cloned().collect()
    }

    pub fn runtime(&self) -> &RuntimeManager {
        &self.inner.runtime
    }

    pub fn set_hardware_probe(&self, probe: HardwareProbe) {
        if let Ok(mut guard) = self.inner.hardware_probe.lock() {
            *guard = Some(probe);
        }
    }

    /// Waits until `model` is loaded (loading or swapping models as needed) and admits one request.
    pub async fn acquire(
        &self,
        model: &LocalModel,
        preset: LoadPreset,
        config: &AppConfig,
        hw: &HardwareSnapshot,
    ) -> Result<Lease, ScheduleError> {
        self.acquire_with_options(model, preset, config, hw, None, RequestPriority::Normal)
            .await
    }

    /// Waits until `model` is loaded and admits one request with optional per-client queue fairness
    /// and request priority (`High` before `Normal` before `Low`, FIFO within each priority).
    pub async fn acquire_with_options(
        &self,
        model: &LocalModel,
        preset: LoadPreset,
        config: &AppConfig,
        hw: &HardwareSnapshot,
        client_key: Option<String>,
        priority: RequestPriority,
    ) -> Result<Lease, ScheduleError> {
        let limits = Limits::from_config(config, hw);
        let backend = discover_runtime_for(model.engine, config, hw)
            .map(|r| r.backend)
            .unwrap_or(hw.recommended_backend);
        // A size measured on an earlier load beats the estimate.
        let vram_bytes = self
            .inner
            .runtime
            .learned_vram(&model.id, backend, &preset)
            .unwrap_or_else(|| {
                planned_local_vram_bytes(
                    model,
                    &preset,
                    backend,
                    limits.vram_budget.unwrap_or_else(|| hw.total_vram_bytes()),
                    hw.ram_available_bytes,
                )
            });
        let request = LoadRequest {
            launch_limit: None,
            purpose: Purpose::User,
            reason: String::new(),
            backend,
            model: model.clone(),
            preset,
            config: config.clone(),
            hw: hw.clone(),
            vram_bytes,
        };
        let model_id = model.id.clone();
        let deadline = Instant::now() + limits.queue_timeout;
        let mut ticket = TicketGuard {
            inner: Arc::clone(&self.inner),
            id: None,
        };

        loop {
            let notified = self.inner.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            {
                let mut st = self.inner.lock();
                if st.closing {
                    return Err(ScheduleError::LoadFailed("Shutting down".into()));
                }
                st.limits = limits;
                if let Some(lease) = self.inner.admit(&mut st, &model_id) {
                    if let Some(id) = ticket.id.take() {
                        st.queue.retain(|t| t.id != id);
                    }
                    drop(st);
                    self.inner.plan_and_notify();
                    return Ok(lease);
                }
                match ticket.id {
                    None => {
                        if st.queue.len() >= limits.max_queue {
                            return Err(ScheduleError::QueueFull(st.queue.len()));
                        }
                        if let Some(ref ck) = client_key
                            && let Some(cap) = limits.effective_per_client_cap()
                        {
                            let client_waiting = st
                                .queue
                                .iter()
                                .filter(|t| t.client_key.as_deref() == Some(ck.as_str()))
                                .count();
                            if client_waiting >= cap {
                                return Err(ScheduleError::QueueFull(st.queue.len()));
                            }
                        }
                        let id = st.next_id;
                        st.next_id += 1;
                        st.record(&model_id, "Waiting for capacity or startup");
                        let ticket_item = Ticket {
                            id,
                            model_id: model_id.clone(),
                            enqueued: Instant::now(),
                            priority,
                            client_key: client_key.clone(),
                            request: request.clone(),
                            failure: None,
                        };
                        if let Some(pos) = st.queue.iter().position(|t| t.priority < priority) {
                            st.queue.insert(pos, ticket_item);
                        } else {
                            st.queue.push_back(ticket_item);
                        }
                        ticket.id = Some(id);
                        tracing::info!(
                            "Queued request for '{model_id}' ({} waiting)",
                            st.queue.len()
                        );
                    }
                    Some(id) => {
                        let failure = st
                            .queue
                            .iter()
                            .find(|t| t.id == id)
                            .and_then(|t| t.failure.clone());
                        if let Some(msg) = failure {
                            // The guard removes the ticket and re-plans once `st` is released.
                            drop(st);
                            return Err(ScheduleError::LoadFailed(msg));
                        }
                    }
                }
            }

            self.inner.plan();

            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || tokio::time::timeout(remaining, notified).await.is_err() {
                self.inner.lock().record(&model_id, "Queue timeout");
                return Err(ScheduleError::QueueTimeout {
                    secs: limits.queue_timeout.as_secs(),
                    model_id,
                });
            }
        }
    }

    /// Admits a request to an already loaded model without queueing or loading.
    pub fn try_acquire_loaded(&self, model_id: &str) -> Option<Lease> {
        let mut st = self.inner.lock();
        self.inner.admit(&mut st, model_id)
    }

    /// Pick and lease the most recent compatible model under a single lock.
    pub fn acquire_default(&self, task: &str) -> Option<Lease> {
        let mut st = self.inner.lock();
        let id = st
            .models
            .iter()
            // Only an explicit user load or request can change the default.
            .filter(|(_, e)| {
                e.purpose == Purpose::User
                    && e.phase == ModelPhase::Ready
                    && !e.oom
                    && e.task == task
            })
            .max_by_key(|(_, e)| e.last_used)
            .map(|(id, _)| id.clone())?;
        self.inner.admit(&mut st, &id)
    }

    /// Loads `model` through the queue (evicting or draining others if needed) without keeping a lease.
    pub async fn load(
        &self,
        model: &LocalModel,
        preset: LoadPreset,
        config: &AppConfig,
        hw: &HardwareSnapshot,
    ) -> Result<LoadedSlotInfo, ScheduleError> {
        let lease = self.acquire(model, preset, config, hw).await?;
        let id = lease.model_id().to_string();
        drop(lease);
        self.inner.runtime.get_slot(&id).await.ok_or_else(|| {
            ScheduleError::LoadFailed(format!("Model '{id}' unloaded right after loading"))
        })
    }

    /// Unloads immediately, cancelling in-flight requests of that model. A model that is still
    /// loading is marked and unloaded as soon as its load finishes.
    pub async fn unload(&self, model_id: &str) -> Result<(), RuntimeError> {
        let generation = {
            let mut st = self.inner.lock();
            if !st.closing {
                st.deferred.insert(
                    model_id.to_owned(),
                    Instant::now() + Duration::from_secs(3600),
                );
                st.knowledge.demand.remove(model_id);
            }
            for waiter in st.queue.iter_mut().filter(|w| w.model_id == model_id) {
                waiter.failure = Some("Model unloaded by operator".into());
            }
            self.inner.notify.notify_waiters();
            match st.models.get_mut(model_id) {
                Some(e) if e.phase == ModelPhase::Loading => {
                    e.cancel.cancel();
                    e.phase = ModelPhase::Unloading;
                    e.load_started = None;
                    return Ok(());
                }
                Some(e) => {
                    e.phase = ModelPhase::Unloading;
                    e.load_started = None;
                    Some(e.generation)
                }
                None => None,
            }
        };
        let result = self.inner.runtime.unload_model(model_id).await;
        {
            let mut st = self.inner.lock();
            if let Some(generation) = generation
                && st
                    .models
                    .get(model_id)
                    .is_some_and(|e| e.generation == generation)
            {
                st.models.remove(model_id);
                st.record(model_id, "Removed from scheduler");
            }
        }
        self.inner.plan_and_notify();
        result
    }

    /// Unloads `model_id` once the requests already using it have finished, and returns `true`
    /// when it is gone. Requests that arrive meanwhile stay queued and load the model again with
    /// their own settings, unlike [`Scheduler::unload`], which fails them.
    ///
    /// When requests still run after `patience`, the model goes back into service unchanged, so
    /// one endless request cannot block all others, and the result is `false`. The same happens
    /// when the returned future is dropped.
    pub async fn unload_when_idle(&self, model_id: &str, patience: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + patience;
        let mut requested = false;
        let _back_into_service = RetireGuard {
            inner: &self.inner,
            model_id,
        };
        loop {
            let notified = self.inner.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let in_use = {
                let mut st = self.inner.lock();
                if st.closing {
                    return true;
                }
                let Some(entry) = st.models.get_mut(model_id) else {
                    return true;
                };
                if requested && !entry.retiring {
                    // Already unloaded and loaded again by a waiting request.
                    return true;
                }
                let in_use = matches!(entry.phase, ModelPhase::Ready | ModelPhase::Draining)
                    && entry.in_flight > 0;
                if in_use && tokio::time::Instant::now() >= deadline {
                    return false;
                }
                entry.retiring = true;
                if entry.phase == ModelPhase::Loading {
                    // Requests waiting for this load are planned again once it has ended.
                    entry.cancel.cancel();
                    entry.phase = ModelPhase::Unloading;
                    entry.load_started = None;
                }
                in_use
            };
            if !requested {
                requested = true;
                self.inner.plan();
            }
            if in_use {
                let _ = tokio::time::timeout_at(deadline, notified).await;
            } else {
                notified.await;
            }
        }
    }

    /// The preset that the current load of `model_id` was requested with, before the scheduler
    /// adapted it to the free memory. `None` when the model is not loaded or loading.
    pub fn requested_preset(&self, model_id: &str) -> Option<LoadPreset> {
        self.inner.lock().models.get(model_id)?.requested.clone()
    }

    /// Whether a request is using `model_id` or waiting for it.
    pub fn is_wanted(&self, model_id: &str) -> bool {
        let st = self.inner.lock();
        st.models.get(model_id).is_some_and(|e| e.in_flight > 0)
            || st.queue.iter().any(|t| t.model_id == model_id)
    }

    /// Whether `model_id` is being loaded, or only unloaded for a moment by
    /// [`Scheduler::unload_when_idle`].
    pub fn is_coming_back(&self, model_id: &str) -> bool {
        self.inner
            .lock()
            .models
            .get(model_id)
            .is_some_and(|e| e.retiring || e.phase == ModelPhase::Loading)
    }

    /// Requests admitted to any model since startup, not counting idle checks. Comparing two
    /// readings shows whether other requests ran in between, even ones that already finished.
    pub fn admitted_requests(&self) -> u64 {
        self.inner.lock().admitted
    }

    pub async fn unload_all(&self) {
        let ids: Vec<_> = self.inner.lock().models.keys().cloned().collect();
        for id in ids {
            let _ = self.unload(&id).await;
        }
    }

    /// Updates the pinned (`keep_loaded`) flag of a currently scheduled model without reloading it.
    pub fn set_pinned(&self, model_id: &str, pinned: bool) {
        let changed = {
            let mut st = self.inner.lock();
            for ticket in st.queue.iter_mut().filter(|t| t.model_id == model_id) {
                ticket.request.preset.keep_loaded = pinned;
            }
            if let Some(entry) = st.models.get_mut(model_id) {
                if let Some((_, preset, _)) = &mut entry.recovery {
                    preset.keep_loaded = pinned;
                }
                if let Some(preset) = &mut entry.requested {
                    preset.keep_loaded = pinned;
                }
                let changed = entry.pinned != pinned;
                entry.pinned = pinned;
                changed
            } else {
                false
            }
        };
        if changed {
            self.inner.plan_and_notify();
        }
    }

    /// Suggested `Retry-After` delay (seconds, clamped to `2..=30`) based on active load ETA and
    /// current queue depth.
    pub fn retry_after_secs(&self) -> u64 {
        let st = self.inner.lock();
        let now = Instant::now();
        let active_eta_secs = st
            .active_load_eta_ms(now)
            .map(|ms| ms.div_ceil(1000))
            .unwrap_or(0);
        let queue_secs = (st.queue.len() as u64).saturating_mul(2);
        active_eta_secs.max(queue_secs).clamp(2, 30)
    }

    pub fn snapshot(&self) -> SchedulerSnapshot {
        let st = self.inner.lock();
        let now = Instant::now();
        let mut models: Vec<ScheduledModel> = st
            .models
            .iter()
            .map(|(id, e)| ScheduledModel {
                model_id: id.clone(),
                phase: e.phase,
                in_flight: e.in_flight,
                vram_bytes: e.vram_bytes,
                pinned: e.pinned,
                cpu_only: e.cpu_only,
                placement: e.placement.clone(),
            })
            .collect();
        models.sort_by(|a, b| a.model_id.cmp(&b.model_id));
        let active_eta = st.active_load_eta_ms(now);
        let mut cumulative_load_ms = active_eta.unwrap_or(0);
        let mut has_estimate = active_eta.is_some();
        let mut seen_models: HashSet<String> = HashSet::new();
        let queue = st
            .queue
            .iter()
            .enumerate()
            .map(|(idx, t)| {
                let estimated_wait_ms = if let Some(entry) = st.models.get(&t.model_id) {
                    match entry.phase {
                        ModelPhase::Loading => {
                            let load_ms = entry.placement.profile.load_ms;
                            if load_ms > 0 {
                                let elapsed_ms = entry.load_started.map_or(0, |s| {
                                    u64::try_from(now.duration_since(s).as_millis())
                                        .unwrap_or(u64::MAX)
                                });
                                Some(load_ms.saturating_sub(elapsed_ms))
                            } else {
                                None
                            }
                        }
                        ModelPhase::Ready => Some(0),
                        _ => has_estimate.then_some(cumulative_load_ms),
                    }
                } else {
                    if seen_models.insert(t.model_id.clone())
                        && let Some(ms) = st.learned_load_ms(&t.request)
                    {
                        cumulative_load_ms = cumulative_load_ms.saturating_add(ms);
                        has_estimate = true;
                    }
                    has_estimate.then_some(cumulative_load_ms)
                };
                QueuedRequest {
                    model_id: t.model_id.clone(),
                    waiting_ms: u64::try_from(now.duration_since(t.enqueued).as_millis())
                        .unwrap_or(u64::MAX),
                    position: idx + 1,
                    estimated_wait_ms,
                    client: t.client_key.clone(),
                }
            })
            .collect();
        SchedulerSnapshot {
            models,
            queue,
            vram_budget_bytes: st.limits.vram_budget,
            max_loaded_models: st
                .limits
                .slot_limit(st.models.values().filter(|e| e.pinned).count()),
        }
    }

    /// Unloads models idle (no in-flight or queued requests) for at least `idle_ttl_secs` (`0` = never).
    pub fn spawn_idle_reaper(&self, idle_ttl_secs: Arc<AtomicU64>) -> tokio::task::JoinHandle<()> {
        let inner = Arc::clone(&self.inner);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(IDLE_REAPER_INTERVAL);
            loop {
                interval.tick().await;
                let ttl = idle_ttl_secs.load(Ordering::Relaxed);
                if ttl == 0 {
                    continue;
                }
                let ttl = Duration::from_secs(ttl);
                let actions: Vec<Action> = {
                    let mut st = inner.lock();
                    let queued: HashSet<String> =
                        st.queue.iter().map(|t| t.model_id.clone()).collect();
                    st.models
                        .iter_mut()
                        .filter(|(id, e)| {
                            e.phase == ModelPhase::Ready
                                && !e.pinned
                                && e.in_flight == 0
                                && e.last_used.elapsed() >= ttl
                                && !queued.contains(*id)
                        })
                        .map(|(id, e)| {
                            tracing::info!(
                                "Idle TTL ({}s) reached for '{id}'; unloading to reclaim VRAM",
                                ttl.as_secs()
                            );
                            e.phase = ModelPhase::Unloading;
                            Action::Unload {
                                model_id: id.clone(),
                                generation: e.generation,
                            }
                        })
                        .collect()
                };
                for action in actions {
                    if let Action::Unload { model_id, .. } = &action {
                        inner
                            .lock()
                            .record(model_id, "Unloading after idle timeout");
                    }
                    Arc::clone(&inner).spawn_action(action);
                }
            }
        })
    }
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn admit(self: &Arc<Self>, st: &mut State, model_id: &str) -> Option<Lease> {
        if st.closing {
            return None;
        }
        let entry = st.models.get_mut(model_id)?;
        if entry.phase != ModelPhase::Ready || entry.oom {
            return None;
        }
        let upstream = entry.upstream.clone()?;
        if entry.purpose != Purpose::User
            && let Some((_, preset, _)) = &entry.recovery
        {
            entry.pinned = preset.keep_loaded;
        }
        entry.purpose = Purpose::User;
        entry.in_flight += 1;
        entry.last_used = Instant::now();
        st.admitted += 1;
        Some(Lease {
            probe: false,
            task: entry.task,
            inner: Arc::clone(self),
            model_id: model_id.to_string(),
            generation: entry.generation,
            upstream,
        })
    }

    fn plan_and_notify(self: &Arc<Self>) {
        self.plan();
        self.notify.notify_waiters();
    }

    /// Decides loads/unloads for the queue. Notifies waiters only when something changed, so
    /// waiters that re-plan after waking do not wake each other in a loop.
    fn plan(self: &Arc<Self>) {
        let mut actions = Vec::new();
        let changed = {
            let mut st = self.lock();
            let before: Vec<(String, ModelPhase)> = st
                .models
                .iter()
                .map(|(k, e)| (k.clone(), e.phase))
                .collect();
            Self::retire_locked(&mut st, &mut actions);
            self.plan_locked(&mut st, &mut actions);
            !actions.is_empty()
                || before
                    .iter()
                    .any(|(k, p)| st.models.get(k).is_none_or(|e| e.phase != *p))
        };
        for action in actions {
            Arc::clone(self).spawn_action(action);
        }
        if changed {
            self.notify.notify_waiters();
        }
    }

    /// Unloads retiring models whose requests have finished and drains the others.
    fn retire_locked(st: &mut State, actions: &mut Vec<Action>) {
        if st.closing {
            return;
        }
        for (id, entry) in &mut st.models {
            if !entry.retiring || !matches!(entry.phase, ModelPhase::Ready | ModelPhase::Draining) {
                continue;
            }
            if entry.in_flight == 0 {
                entry.phase = ModelPhase::Unloading;
                entry.load_started = None;
                actions.push(Action::Unload {
                    model_id: id.clone(),
                    generation: entry.generation,
                });
            } else {
                entry.phase = ModelPhase::Draining;
            }
        }
    }

    fn plan_locked(&self, st: &mut State, actions: &mut Vec<Action>) {
        if st.closing {
            return;
        }
        // Draining marks are recomputed from the current queue on every pass.
        for entry in st.models.values_mut() {
            if entry.phase == ModelPhase::Draining && !entry.retiring {
                entry.phase = ModelPhase::Ready;
            }
        }

        let limits = st.limits;
        let mut seen = HashSet::new();
        let pending: Vec<(String, LoadRequest)> = st
            .queue
            .iter()
            .filter(|t| t.failure.is_none())
            .filter(|t| seen.insert(t.model_id.clone()))
            .map(|t| (t.model_id.clone(), t.request.clone()))
            .collect();
        let queued_ids: HashSet<u64> = st.queue.iter().map(|t| t.id).collect();
        let waiting_per_model = st.queue.iter().fold(HashMap::new(), |mut acc, t| {
            *acc.entry(t.model_id.clone()).or_insert(0usize) += 1;
            acc
        });

        // Models wanted by requests older than the one being planned; they are never victims, so
        // a freshly loaded model serves its whole waiting batch before it can be swapped out.
        let mut wanted_earlier: HashSet<String> = HashSet::new();
        // When a head-of-line request cannot load right now, subsequent requests may still bypass
        // it if they are CPU-only or target a different free CUDA device without taking capacity
        // (slots or VRAM budget) reserved for the blocked head-of-line model(s).
        let mut hol_blocked = false;
        let mut reserved_global = false;
        let mut reserved_devices: HashSet<String> = HashSet::new();
        let mut reserved_slots: usize = 0;
        let mut reserved_vram: u64 = 0;
        let mut planned_victims: HashSet<String> = st
            .models
            .iter()
            .filter(|(_, e)| matches!(e.phase, ModelPhase::Draining | ModelPhase::Unloading))
            .map(|(id, _)| id.clone())
            .collect();

        for (model_id, mut request) in pending {
            if !wanted_earlier.insert(model_id.clone()) {
                continue;
            }
            if st.models.contains_key(&model_id) {
                // Loading, ready (waiter is about to be admitted) or unloading: nothing to plan yet.
                continue;
            }
            let cpu_only = request.is_cpu_only();
            if hol_blocked && !cpu_only {
                if request.purpose != Purpose::User || reserved_global {
                    continue;
                }
                if let Some(ref dev) = request.preset.cuda_device
                    && reserved_devices.contains(dev)
                {
                    continue;
                }
            }
            let requested = request.preset.clone();
            let adapt_res = if hol_blocked && !cpu_only {
                request.adapt_excluding(st, &reserved_devices)
            } else {
                request.adapt(st)
            };
            if let Err(reason) = adapt_res {
                if hol_blocked && !cpu_only {
                    // Defer until head-of-line finishes freeing resources.
                    continue;
                }
                st.record(&model_id, &reason);
                for t in st.queue.iter_mut().filter(|t| t.model_id == model_id) {
                    t.failure = Some(reason.clone());
                }
                self.notify.notify_waiters();
                continue;
            }
            if request.purpose != Purpose::User && !request.has_headroom() {
                continue;
            }
            // CPU-only models neither take nor free a GPU model slot.
            let active = st.models.values().filter(|e| !e.cpu_only).count();
            let pinned_count = st
                .models
                .values()
                .filter(|e| e.pinned && !e.cpu_only)
                .count();
            let used: u64 = st.models.values().map(|e| e.vram_bytes).sum();
            let device = request.preset.cuda_device.as_ref();
            if hol_blocked && !cpu_only {
                let Some(dev) = device else {
                    continue;
                };
                if reserved_devices.contains(dev) {
                    continue;
                }
            }
            let mut on_device: u64 = st
                .models
                .values()
                .filter(|m| m.device.as_ref() == device)
                .map(|m| m.vram_bytes)
                .sum();
            let cap = device
                .filter(|_| limits.vram_budget.is_some())
                .and_then(|id| {
                    request
                        .hw
                        .gpus
                        .iter()
                        .find(|g| g.details.cuda_uuid.as_ref() == Some(id))
                })
                .map(|g| {
                    g.vram_total_bytes
                        .saturating_sub(reserve(g.vram_total_bytes, &request.config))
                });
            let fits = |count, bytes, placed: u64| {
                cpu_only
                    || limits.fits(count, pinned_count, bytes, request.vram_bytes)
                        && cap
                            .is_none_or(|limit| placed.saturating_add(request.vram_bytes) <= limit)
            };
            let preserves_hol_capacity = if hol_blocked && !cpu_only {
                let active_after_victims = st
                    .models
                    .iter()
                    .filter(|(id, e)| !e.cpu_only && !planned_victims.contains(*id))
                    .count();
                let used_after_victims: u64 = st
                    .models
                    .iter()
                    .filter(|(id, _)| !planned_victims.contains(*id))
                    .map(|(_, e)| e.vram_bytes)
                    .sum();
                let slots_ok =
                    active_after_victims + reserved_slots < limits.slot_limit(pinned_count);
                let vram_ok = limits.vram_budget.is_none_or(|budget| {
                    used_after_victims
                        .saturating_add(reserved_vram)
                        .saturating_add(request.vram_bytes)
                        <= budget
                });
                slots_ok && vram_ok
            } else {
                true
            };
            if fits(active, used, on_device) && preserves_hol_capacity {
                // Carry the actual room admitted here through the final hardware probe.
                request.launch_limit = limits.vram_budget.map(|budget| {
                    let remaining = budget.saturating_sub(used);
                    cap.map_or(remaining, |n| remaining.min(n.saturating_sub(on_device)))
                });
                let generation = st.next_id;
                st.next_id += 1;
                let key = request.key(device.map(String::as_str));
                let profile = st.knowledge.profiles.get(&key).cloned().unwrap_or_default();
                let cancel = CancellationToken::new();
                st.models.insert(
                    model_id.clone(),
                    ModelEntry {
                        purpose: request.purpose,
                        phase: ModelPhase::Loading,
                        placement: Placement {
                            device: device.cloned(),
                            reason: match request.purpose {
                                Purpose::User => request.reason.clone(),
                                Purpose::Check => format!("Health check · {}", request.reason),
                                Purpose::Predict => {
                                    format!("Predicted demand · {}", request.reason)
                                }
                            },
                            profile,
                            ..Default::default()
                        },
                        recovery: Some((
                            request.model.clone(),
                            request.preset.clone(),
                            request.backend,
                        )),
                        key,
                        slot: None,
                        oom: false,
                        generation,
                        in_flight: 0,
                        vram_bytes: request.vram_bytes,
                        // An idle check should never create a new permanent resident.
                        pinned: request.purpose == Purpose::User && request.preset.keep_loaded,
                        cpu_only,
                        device: request.preset.cuda_device.clone(),
                        task: request.model.task(&request.preset),
                        upstream: None,
                        last_used: Instant::now(),
                        load_started: Some(Instant::now()),
                        cancel: cancel.clone(),
                        batch: HashSet::new(),
                        retiring: false,
                        requested: Some(requested),
                    },
                );
                let placement = device
                    .and_then(|id| {
                        request
                            .hw
                            .gpus
                            .iter()
                            .find(|g| g.details.cuda_uuid.as_ref() == Some(id))
                    })
                    .map_or_else(
                        || "runtime placement".to_owned(),
                        |g| format!("GPU {}", g.index),
                    );
                let layers = request
                    .preset
                    .gpu_layers
                    .map_or_else(String::new, |n| format!(", {n} GPU layers"));
                st.record(
                    &model_id,
                    format!(
                        "Loading on {placement}, {} MiB planned{layers}",
                        request.vram_bytes >> 20
                    ),
                );
                tracing::info!("Scheduling load of '{model_id}'");
                actions.push(Action::Load {
                    model_id,
                    generation,
                    request: Box::new(request),
                    cancel,
                });
                continue;
            }

            if request.purpose != Purpose::User || hol_blocked {
                continue;
            }
            let mut candidates: Vec<(&String, &ModelEntry)> = st
                .models
                .iter()
                .filter(|(id, e)| {
                    e.phase == ModelPhase::Ready
                        && !e.pinned
                        && !e.cpu_only
                        && !wanted_earlier.contains(*id)
                        && e.batch.is_disjoint(&queued_ids)
                })
                .collect();
            candidates.sort_by_key(|(id, e)| {
                (
                    cap.is_some() && e.device.as_ref() != device,
                    e.in_flight > 0,
                    waiting_per_model.get(*id).copied().unwrap_or(0),
                    e.last_used,
                )
            });
            let mut victims = Vec::new();
            let (mut active_after, mut used_after) = (active, used);
            for (id, entry) in candidates {
                if fits(active_after, used_after, on_device) {
                    break;
                }
                victims.push(id.clone());
                active_after -= 1;
                used_after = used_after.saturating_sub(entry.vram_bytes);
                if entry.device.as_ref() == device {
                    on_device = on_device.saturating_sub(entry.vram_bytes);
                }
            }
            if fits(active_after, used_after, on_device) {
                for id in victims {
                    if let Some(entry) = st.models.get_mut(&id) {
                        planned_victims.insert(id.clone());
                        if entry.in_flight == 0 {
                            tracing::info!("Unloading '{id}' to make room for '{model_id}'");
                            entry.phase = ModelPhase::Unloading;
                            entry.load_started = None;
                            actions.push(Action::Unload {
                                model_id: id.clone(),
                                generation: entry.generation,
                            });
                            st.record(&id, format!("Unloading to make room for {model_id}"));
                        } else {
                            entry.phase = ModelPhase::Draining;
                        }
                    }
                }
            }
            // Head of line is waiting for eviction/VRAM/slots: remember its requirements so
            // subsequent CPU-only requests or requests targeting a different free CUDA device can
            // proceed without stealing capacity needed by this model.
            hol_blocked = true;
            reserved_slots = reserved_slots.saturating_add(1);
            reserved_vram = reserved_vram.saturating_add(request.vram_bytes);
            if let Some(dev) = device {
                reserved_devices.insert(dev.clone());
            } else {
                reserved_global = true;
            }
        }
    }

    fn spawn_action(self: Arc<Self>, action: Action) {
        tokio::spawn(async move {
            match action {
                Action::Load {
                    model_id,
                    generation,
                    request,
                    cancel,
                } => self.run_load(model_id, generation, *request, cancel).await,
                Action::Unload {
                    model_id,
                    generation,
                } => self.run_unload(model_id, generation).await,
            }
        });
    }

    async fn run_load(
        self: Arc<Self>,
        model_id: String,
        generation: u64,
        mut request: LoadRequest,
        cancel: CancellationToken,
    ) {
        let probe = self.hardware_probe.lock().ok().and_then(|g| g.clone());
        let hw = match probe {
            Some(probe) => tokio::task::spawn_blocking(move || probe())
                .await
                .unwrap_or_else(|_| request.hw.clone()),
            None => request.hw.clone(),
        };
        let cancelled = {
            let st = self.lock();
            cancel.is_cancelled()
                || st.closing
                || !st
                    .models
                    .get(&model_id)
                    .is_some_and(|e| e.generation == generation && e.phase == ModelPhase::Loading)
        };
        if cancelled {
            self.run_unload(model_id, generation).await;
            return;
        }
        let started = Instant::now();
        let mut retried = false;
        let result = loop {
            let result = self
                .runtime
                .load_model_with_limit_cancellable(
                    &request.model,
                    request.preset.clone(),
                    &request.config,
                    &hw,
                    request.launch_limit,
                    cancel.clone(),
                )
                .await;
            if retried
                || cancel.is_cancelled()
                || matches!(&result, Err(RuntimeError::Cancelled(_)))
                || !request.config.server.auto_recovery
                || !result.as_ref().is_err_and(|e| is_oom(&e.to_string()))
                || !request.reduce_memory()
            {
                break result;
            }
            let mut st = self.lock();
            if st.closing
                || !st
                    .models
                    .get(&model_id)
                    .is_some_and(|e| e.generation == generation && e.phase == ModelPhase::Loading)
            {
                break result;
            }
            retried = true;
            st.record(
                &model_id,
                "Out of memory, retrying startup with CPU offload",
            );
        };
        let mut unload_again = false;
        {
            let mut st = self.lock();
            let batch: HashSet<u64> = st
                .queue
                .iter()
                .filter(|t| t.model_id == model_id)
                .map(|t| t.id)
                .collect();
            let State {
                knowledge, models, ..
            } = &mut *st;
            match result {
                Ok(slot) => {
                    if !models.contains_key(&model_id) {
                        // Forgotten while loading (e.g. unload all): do not leave it running untracked.
                        unload_again = true;
                    } else if let Some(entry) = models.get_mut(&model_id)
                        && entry.generation == generation
                    {
                        if entry.phase == ModelPhase::Unloading {
                            unload_again = true;
                        } else {
                            entry.phase = ModelPhase::Ready;
                            entry.load_started = None;
                            if retried {
                                entry.placement.reason = "OOM offload".into();
                                entry.placement.recoveries += 1;
                                entry.key = request.key(entry.device.as_deref());
                                entry.placement.profile = knowledge
                                    .profiles
                                    .get(&entry.key)
                                    .cloned()
                                    .unwrap_or_default();
                                entry.recovery = Some((
                                    request.model.clone(),
                                    request.preset.clone(),
                                    request.backend,
                                ));
                            }
                            entry.slot = Some(slot.slot_id);
                            learning::loaded(entry, started.elapsed());
                            knowledge.remember(entry);
                            entry.batch = batch;
                            entry.upstream = Some(slot.upstream_base_url());
                            if slot.estimated_vram_bytes > 0
                                && slot.backend != enif_core::BackendPreference::Cpu
                            {
                                let local_est =
                                    slot.local_estimated_vram_bytes.unwrap_or_else(|| {
                                        let nodes = enif_core::vram::distributed_node_count(
                                            request.model.engine,
                                            &request.preset,
                                        );
                                        if nodes > 1 {
                                            slot.estimated_vram_bytes.div_ceil(u64::from(nodes))
                                        } else {
                                            slot.estimated_vram_bytes
                                        }
                                    });
                                entry.vram_bytes =
                                    local_est.max(entry.placement.profile.peak_bytes);
                            }
                            entry.last_used = Instant::now();
                            st.record(&model_id, "Ready");
                        }
                    }
                }
                Err(err) => {
                    st.load_ended(&model_id, generation, &err);
                }
            }
        }
        if unload_again {
            self.run_unload(model_id, generation).await;
        } else {
            self.plan_and_notify();
        }
    }

    async fn run_unload(self: Arc<Self>, model_id: String, generation: u64) {
        if self
            .lock()
            .models
            .get(&model_id)
            .is_some_and(|e| e.generation != generation)
        {
            return;
        }
        let _ = self.runtime.unload_model(&model_id).await;
        {
            let mut st = self.lock();
            if st
                .models
                .get(&model_id)
                .is_some_and(|e| e.generation == generation)
            {
                st.models.remove(&model_id);
            }
        }
        self.plan_and_notify();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn limits(max_loaded: usize, budget: Option<u64>) -> Limits {
        Limits {
            max_loaded,
            vram_budget: budget,
            max_queue: 8,
            max_queue_per_client: None,
            queue_timeout: Duration::from_secs(1),
        }
    }

    #[test]
    fn fits_respects_slot_count_and_vram_budget() {
        let l = limits(2, Some(24 * GIB));
        assert!(
            l.fits(0, 0, 0, 40 * GIB),
            "an oversized model may run alone"
        );
        assert!(l.fits(1, 0, 10 * GIB, 12 * GIB));
        assert!(!l.fits(1, 0, 10 * GIB, 16 * GIB), "over the VRAM budget");
        assert!(!l.fits(2, 0, 0, GIB), "over the slot count");
        assert!(!l.fits(1, 1, 4 * GIB, 22 * GIB), "pinned VRAM is reserved");
        assert!(
            l.fits(2, 2, 2 * GIB, 16 * GIB),
            "pinned utility slots do not block an on-demand slot that fits in VRAM"
        );
        assert!(
            limits(4, None).fits(3, 0, 100 * GIB, 100 * GIB),
            "VRAM checks off"
        );
    }

    fn entry(phase: ModelPhase, in_flight: usize, vram: u64) -> ModelEntry {
        ModelEntry {
            purpose: Purpose::User,
            placement: Default::default(),
            slot: None,
            key: String::new(),
            oom: false,
            recovery: None,
            phase,
            generation: 1,
            in_flight,
            vram_bytes: vram,
            pinned: false,
            cpu_only: false,
            task: "chat",
            device: None,
            upstream: Some("http://127.0.0.1:1".into()),
            last_used: Instant::now(),
            load_started: (phase == ModelPhase::Loading).then(Instant::now),
            cancel: CancellationToken::new(),
            batch: HashSet::new(),
            retiring: false,
            requested: None,
        }
    }

    /// Longer than any wait in these tests.
    const PATIENCE: Duration = Duration::from_secs(30);

    fn pinned_entry(phase: ModelPhase, in_flight: usize, vram: u64) -> ModelEntry {
        let mut e = entry(phase, in_flight, vram);
        e.pinned = true;
        e
    }

    fn ticket(id: u64, model_id: &str, vram: u64) -> Ticket {
        let model: LocalModel = serde_json::from_value(serde_json::json!({
            "id": model_id,
            "display_name": model_id,
            "path": format!("{model_id}.gguf"),
            "shard_paths": [],
            "total_bytes": vram,
        }))
        .expect("fixture model must deserialize");
        Ticket {
            id,
            model_id: model_id.to_string(),
            enqueued: Instant::now(),
            priority: RequestPriority::Normal,
            client_key: None,
            request: LoadRequest {
                launch_limit: None,
                purpose: Purpose::User,
                reason: String::new(),
                backend: enif_core::BackendPreference::Auto,
                model,
                preset: LoadPreset::default(),
                config: AppConfig::default(),
                hw: enif_hw::detect_hardware(),
                vram_bytes: vram,
            },
            failure: None,
        }
    }

    fn scheduler_with(
        models: Vec<(&str, ModelEntry)>,
        queue: Vec<Ticket>,
        l: Limits,
    ) -> Arc<Inner> {
        let inner = Scheduler::new(RuntimeManager::new()).inner;
        {
            let mut st = inner.lock();
            st.limits = l;
            st.next_id = 100;
            for (id, e) in models {
                st.models.insert(id.to_string(), e);
            }
            st.queue = queue.into();
        }
        inner
    }

    #[test]
    fn busy_model_is_drained_not_killed_and_idle_model_is_unloaded_first() {
        let inner = scheduler_with(
            vec![
                ("busy", entry(ModelPhase::Ready, 2, 10 * GIB)),
                ("idle", entry(ModelPhase::Ready, 0, 10 * GIB)),
            ],
            vec![ticket(1, "new", 10 * GIB)],
            limits(2, Some(24 * GIB)),
        );
        let mut actions = Vec::new();
        let mut st = inner.lock();
        inner.plan_locked(&mut st, &mut actions);
        assert_eq!(st.models["idle"].phase, ModelPhase::Unloading);
        assert_eq!(st.models["busy"].phase, ModelPhase::Ready);
        assert!(matches!(&actions[..], [Action::Unload { model_id, .. }] if model_id == "idle"));
    }

    #[test]
    fn only_busy_victims_are_drained_and_head_of_line_blocks_later_requests() {
        let inner = scheduler_with(
            vec![("busy", entry(ModelPhase::Ready, 1, 20 * GIB))],
            vec![ticket(1, "big", 20 * GIB), ticket(2, "small", GIB)],
            limits(4, Some(24 * GIB)),
        );
        let mut actions = Vec::new();
        let mut st = inner.lock();
        inner.plan_locked(&mut st, &mut actions);
        assert_eq!(st.models["busy"].phase, ModelPhase::Draining);
        assert!(
            actions.is_empty(),
            "nothing loads while the head request waits"
        );
        assert!(!st.models.contains_key("small"));
    }

    #[test]
    fn freshly_loaded_model_serves_its_older_waiters_before_eviction() {
        let inner = scheduler_with(
            vec![("a", entry(ModelPhase::Ready, 0, 20 * GIB))],
            vec![ticket(1, "a", 20 * GIB), ticket(2, "b", 20 * GIB)],
            limits(4, Some(24 * GIB)),
        );
        let mut actions = Vec::new();
        let mut st = inner.lock();
        inner.plan_locked(&mut st, &mut actions);
        assert_eq!(st.models["a"].phase, ModelPhase::Ready);
        assert!(actions.is_empty());
    }

    #[test]
    fn waiting_batch_is_served_before_an_older_request_for_another_model_swaps_it_out() {
        // Queue order: b (older) then a's batch, which was waiting when a finished loading.
        let mut ready = entry(ModelPhase::Ready, 1, 20 * GIB);
        ready.batch = [3, 4].into_iter().collect();
        let inner = scheduler_with(
            vec![("a", ready)],
            vec![
                ticket(2, "b", 20 * GIB),
                ticket(3, "a", 20 * GIB),
                ticket(4, "a", 20 * GIB),
            ],
            limits(1, Some(24 * GIB)),
        );
        let mut actions = Vec::new();
        let mut st = inner.lock();
        inner.plan_locked(&mut st, &mut actions);
        assert_eq!(
            st.models["a"].phase,
            ModelPhase::Ready,
            "batch still admitting"
        );
        st.queue.retain(|t| t.id == 2);
        inner.plan_locked(&mut st, &mut actions);
        assert_eq!(
            st.models["a"].phase,
            ModelPhase::Draining,
            "batch done, b gets its swap"
        );
    }

    #[tokio::test]
    async fn abandoned_requests_leave_the_queue() {
        let scheduler = Scheduler::new(RuntimeManager::new());
        let hw = enif_hw::detect_hardware();
        let mut config = AppConfig::default();
        config.server.max_loaded_models = 1;
        config.server.queue_timeout_secs = 60;
        // Occupy the only slot so the next request has to queue.
        {
            let mut st = scheduler.inner.lock();
            st.models
                .insert("busy".into(), entry(ModelPhase::Ready, 1, GIB));
        }
        let model = ticket(0, "waiting", GIB).request.model;
        let pending = scheduler.acquire(&model, LoadPreset::default(), &config, &hw);
        let outcome = tokio::time::timeout(Duration::from_millis(100), pending).await;
        assert!(
            outcome.is_err(),
            "request was still queued when the client went away"
        );
        assert!(
            scheduler.snapshot().queue.is_empty(),
            "dropped request must not stay queued"
        );
    }

    #[test]
    fn unloading_a_loading_model_defers_until_the_load_finishes() {
        let inner = scheduler_with(
            vec![("m", entry(ModelPhase::Loading, 0, GIB))],
            Vec::new(),
            limits(2, None),
        );
        let scheduler = Scheduler { inner };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        rt.block_on(async { scheduler.unload("m").await })
            .expect("deferred unload");
        assert_eq!(
            scheduler.inner.lock().models["m"].phase,
            ModelPhase::Unloading
        );
    }

    #[test]
    fn requests_for_same_model_share_one_load() {
        let inner = scheduler_with(
            Vec::new(),
            vec![
                ticket(1, "a", GIB),
                ticket(2, "a", GIB),
                ticket(3, "b", GIB),
            ],
            limits(4, Some(24 * GIB)),
        );
        let mut actions = Vec::new();
        let mut st = inner.lock();
        inner.plan_locked(&mut st, &mut actions);
        let loads: Vec<&str> = actions
            .iter()
            .filter_map(|a| match a {
                Action::Load { model_id, .. } => Some(model_id.as_str()),
                Action::Unload { .. } => None,
            })
            .collect();
        assert_eq!(loads, vec!["a", "b"]);
    }

    #[test]
    fn defaults_lease_only_the_requested_task() {
        let mut speech = entry(ModelPhase::Ready, 0, GIB);
        speech.task = "audio";
        let scheduler = Scheduler {
            inner: scheduler_with(
                vec![
                    ("llm", entry(ModelPhase::Ready, 0, GIB)),
                    ("whisper", speech),
                ],
                vec![],
                limits(2, None),
            ),
        };
        assert_eq!(
            scheduler.acquire_default("audio").unwrap().model_id(),
            "whisper"
        );
        assert_eq!(scheduler.acquire_default("chat").unwrap().model_id(), "llm");
        assert!(scheduler.acquire_default("images").is_none());
    }

    #[test]
    fn automatic_llm_shares_a_gpu_with_pinned_whisper_without_changing_the_preset() {
        let mut t = ticket(1, "llm", 22 * GIB);
        t.request.hw.ram_available_bytes = 64 * GIB;
        t.request.model.metadata = Some(
            serde_json::from_value(serde_json::json!({
                "version":3,"kv_count":0,"tensor_count":0,"block_count":40,
                "is_embedding_model":false,"supports_vision":false,"has_chat_template":true
            }))
            .unwrap(),
        );
        let inner = scheduler_with(
            vec![("whisper", pinned_entry(ModelPhase::Ready, 1, 4 * GIB))],
            vec![t],
            limits(1, Some(24 * GIB)),
        );
        let mut st = inner.lock();
        let mut actions = vec![];
        inner.plan_locked(&mut st, &mut actions);
        let [Action::Load { request, .. }] = actions.as_slice() else {
            panic!("expected a single load")
        };
        assert!(matches!(request.preset.gpu_layers, Some(1..=39)));
        assert!(request.vram_bytes <= 20 * GIB);
        assert_eq!(request.launch_limit, Some(20 * GIB));
        assert_eq!(st.models["whisper"].phase, ModelPhase::Ready);
        assert_eq!(st.queue[0].request.preset.gpu_layers, None);
        assert!(st.history[0].2.contains("GPU layers"));
    }

    #[test]
    fn automatic_cuda_preserves_the_large_card_for_an_llm() {
        if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some() {
            return;
        }
        let mut t = ticket(1, "whisper", 2 * GIB);
        t.request.backend = enif_core::BackendPreference::Cuda;
        t.request.model.engine = enif_core::ModelEngine::WhisperCpp;
        t.request.hw.gpus = [24, 8]
            .into_iter()
            .enumerate()
            .map(|(index, gib)| enif_hw::GpuInfo {
                index,
                name: format!("Card {index}"),
                vendor: enif_hw::GpuVendor::Nvidia,
                vram_total_bytes: gib * GIB,
                vram_free_bytes: gib * GIB,
                vram_used_bytes: 0,
                vram_budget_bytes: gib * GIB,
                is_integrated: false,
                is_unified_memory: false,
                supported_backends: vec![t.request.backend],
                details: enif_hw::GpuDetails {
                    cuda_uuid: Some(format!("GPU-{index}")),
                    ..Default::default()
                },
            })
            .collect();
        let inner = scheduler_with(vec![], vec![], limits(1, Some(30 * GIB)));
        let mut st = inner.lock();
        let mut llm = t.request.clone();
        t.request.adapt(&st).unwrap();
        assert_eq!(t.request.preset.cuda_device.as_deref(), Some("GPU-1"));
        let mut speed = llm.clone();
        for (id, load_ms) in [("GPU-0", 200), ("GPU-1", 2000)] {
            st.knowledge.profiles.insert(
                speed.key(Some(id)),
                Profile {
                    requests: 3,
                    peak_bytes: 2 * GIB,
                    load_ms,
                    ..Default::default()
                },
            );
        }
        speed.adapt(&st).unwrap();
        assert_eq!(speed.preset.cuda_device.as_deref(), Some("GPU-0"));
        assert_eq!(speed.reason, "Learned speed");
        assert!(speed.vram_bytes > 2 * GIB);
        st.knowledge.profiles.clear();
        let mut speech = pinned_entry(ModelPhase::Ready, 1, 2 * GIB);
        speech.device = t.request.preset.cuda_device;
        st.models.insert("whisper".into(), speech);
        llm.model.engine = enif_core::ModelEngine::LlamaCpp;
        llm.vram_bytes = 7 * GIB;
        llm.adapt(&st).unwrap();
        assert_eq!(llm.preset.cuda_device.as_deref(), Some("GPU-0"));
    }

    #[test]
    fn release_guard_implicit_requests_ignore_background_loads() {
        for purpose in [Purpose::Check, Purpose::Predict] {
            let mut current = entry(ModelPhase::Ready, 0, 0);
            current.last_used = Instant::now() - Duration::from_secs(90);
            let mut spare = entry(ModelPhase::Ready, 0, 0);
            spare.purpose = purpose;
            let s = Scheduler {
                inner: scheduler_with(
                    vec![("active", current), ("spare", spare)],
                    vec![],
                    limits(2, None),
                ),
            };
            assert_eq!(s.acquire_default("chat").unwrap().model_id(), "active");
            s.inner.lock().models.remove("active");
            assert!(s.acquire_default("chat").is_none());
            assert!(s.try_acquire_loaded("spare").is_some());
            assert_eq!(s.acquire_default("chat").unwrap().model_id(), "spare");
        }
    }

    #[test]
    fn background_load_restores_the_saved_pin_on_first_request() {
        let mut standby = entry(ModelPhase::Ready, 0, 0);
        standby.purpose = Purpose::Check;
        let mut req = ticket(1, "speech", 0).request;
        req.preset.keep_loaded = true;
        standby.recovery = Some((req.model, req.preset, req.backend));
        let s = Scheduler {
            inner: scheduler_with(vec![("speech", standby)], vec![], limits(1, None)),
        };
        assert!(!s.snapshot().models[0].pinned);
        let _lease = s.try_acquire_loaded("speech").unwrap();
        assert!(s.snapshot().models[0].pinned);
    }

    #[tokio::test]
    async fn closing_preserves_demand_but_explicit_unload_forgets_it() {
        for shutdown in [true, false] {
            let inner = scheduler_with(
                vec![("a", entry(ModelPhase::Loading, 0, 0))],
                vec![ticket(4, "a", 0)],
                limits(2, None),
            );
            let scheduler = Scheduler { inner };
            scheduler.observe("a", 1, true, None, 100, None);
            if shutdown {
                scheduler.close();
            }
            scheduler.unload_all().await;
            let mut st = scheduler.inner.lock();
            assert_eq!(st.knowledge.demand.contains_key("a"), shutdown);
            assert!(st.queue[0].failure.is_some());
            st.models.clear();
            let mut actions = vec![];
            scheduler.inner.plan_locked(&mut st, &mut actions);
            assert!(actions.is_empty());
        }
    }

    #[test]
    fn spare_work_cannot_drain_and_probes_yield_to_foreground() {
        let mut t = ticket(1, "other", 0);
        t.request.purpose = Purpose::Check;
        let inner = scheduler_with(
            vec![("live", entry(ModelPhase::Ready, 0, 0))],
            vec![t],
            limits(1, None),
        );
        let mut actions = vec![];
        {
            let mut st = inner.lock();
            inner.plan_locked(&mut st, &mut actions);
            assert!(actions.is_empty());
            assert_eq!(st.models["live"].phase, ModelPhase::Ready);
            st.queue.clear();
            st.models.get_mut("live").unwrap().last_used = Instant::now() - Duration::from_secs(11);
        }
        let s = Scheduler { inner };
        let before = s.inner.lock().models["live"].last_used;
        let lease = s.probe("live").unwrap();
        assert!(!lease.interrupted());
        drop(lease);
        assert_eq!(s.inner.lock().models["live"].last_used, before);
        let lease = s.probe("live").unwrap();
        let _user = s.try_acquire_loaded("live").unwrap();
        assert!(lease.interrupted());
        assert!(s.probe("live").is_none());
    }

    #[test]
    fn predictions_need_repeated_recent_demand() {
        let s = Scheduler::new(RuntimeManager::new());
        let m = [ticket(1, "hot", 0).request.model];
        let now = chrono::Utc::now().timestamp();
        s.inner.lock().knowledge.demand.insert(
            "hot".into(),
            learning::Demand {
                count: 2,
                last: now - 50,
                interval: 60,
            },
        );
        assert!(s.predicted(&m).is_none());
        s.inner
            .lock()
            .knowledge
            .demand
            .get_mut("hot")
            .unwrap()
            .count = 3;
        assert_eq!(s.predicted(&m).as_deref(), Some("hot"));
        s.inner.lock().knowledge.demand.get_mut("hot").unwrap().last = now - 500;
        assert!(s.predicted(&m).is_none());
    }

    #[test]
    fn profiles_survive_restart_and_do_not_mix_generations_or_cards() {
        let inner = scheduler_with(
            vec![("alpha", entry(ModelPhase::Ready, 0, 1))],
            vec![],
            limits(2, None),
        );
        let scheduler = Scheduler { inner };
        let mut r = ticket(1, "alpha", GIB).request;
        let key = r.key(Some("GPU-1"));
        scheduler.inner.lock().models.get_mut("alpha").unwrap().key = key.clone();
        let path = std::env::temp_dir().join(format!("enif-{}.json", uuid::Uuid::new_v4()));
        scheduler.open_profiles(path.clone());
        scheduler.observe("alpha", 2, true, None, 800, Some(1.));
        scheduler.observe("alpha", 1, true, None, 120, Some(32.));
        scheduler.observe("alpha", 1, true, None, 120, Some(32.));
        scheduler.flush_profiles().unwrap();
        let second = Scheduler::new(RuntimeManager::new());
        second.open_profiles(path.clone());
        std::fs::remove_file(path).unwrap();
        let st = second.inner.lock();
        assert_eq!(st.knowledge.demand["alpha"].count, 2);
        assert_eq!(r.cost(&st, Some("GPU-1")).1, Some(2000));
        assert_eq!(r.cost(&st, Some("GPU-2")).1, None);
        r.preset.gpu_layers = Some(0);
        assert_eq!(r.cost(&st, Some("GPU-1")).1, None);
    }

    #[test]
    fn automatic_recovery_is_bounded_and_respects_manual_settings() {
        let mut r = ticket(1, "alpha", GIB).request;
        r.backend = enif_core::BackendPreference::Cuda;
        assert!(is_oom("error: cudaMalloc failed"));
        assert!(!is_oom("bad input"));
        assert!(r.reduce_memory());
        assert!(!r.reduce_memory());
        r.preset.gpu_layers = Some(10);
        assert!(!r.reduce_memory());
        assert_eq!(r.preset.gpu_layers, Some(10));
        let inner = scheduler_with(vec![], vec![], limits(1, None));
        let mut st = inner.lock();
        let now = Instant::now();
        assert!(st.retry_allowed("a", now));
        assert!(st.retry_allowed("a", now));
        assert!(!st.retry_allowed("a", now));
        assert!(st.retry_allowed("a", now + Duration::from_secs(301)));
    }

    #[test]
    fn pinning_a_queued_request_survives_startup() {
        let scheduler = Scheduler {
            inner: scheduler_with(vec![], vec![ticket(1, "speech", GIB)], limits(1, None)),
        };
        scheduler.set_pinned("speech", true);
        let mut st = scheduler.inner.lock();
        scheduler.inner.plan_locked(&mut st, &mut Vec::new());
        assert!(st.models["speech"].pinned);
        drop(st);
        assert_eq!(scheduler.snapshot().max_loaded_models, 2);
    }

    #[test]
    fn oversized_request_fails_without_evicting_anything() {
        let inner = scheduler_with(
            vec![
                ("speech", pinned_entry(ModelPhase::Ready, 0, 3 * GIB)),
                ("idle", entry(ModelPhase::Ready, 0, GIB)),
            ],
            vec![ticket(1, "large", 23 * GIB)],
            limits(3, Some(24 * GIB)),
        );
        let mut st = inner.lock();
        let mut actions = Vec::new();
        inner.plan_locked(&mut st, &mut actions);
        assert!(actions.is_empty());
        assert!(st.queue[0].failure.as_ref().unwrap().contains("pinned"));
    }

    #[test]
    fn pinned_models_are_never_evicted_when_swapping_on_demand_models() {
        // Whisper (2 GiB) is pinned; LLM A (16 GiB) is idle on-demand; Image gen B (16 GiB) arrives.
        let inner = scheduler_with(
            vec![
                ("whisper", pinned_entry(ModelPhase::Ready, 0, 2 * GIB)),
                ("llm-a", entry(ModelPhase::Ready, 0, 16 * GIB)),
            ],
            vec![ticket(1, "sd-flux", 16 * GIB)],
            limits(2, Some(24 * GIB)),
        );
        let mut actions = Vec::new();
        let mut st = inner.lock();
        inner.plan_locked(&mut st, &mut actions);
        assert_eq!(
            st.models["whisper"].phase,
            ModelPhase::Ready,
            "pinned STT slot stays resident"
        );
        assert_eq!(
            st.models["llm-a"].phase,
            ModelPhase::Unloading,
            "on-demand LLM is evicted to make room for image generation"
        );
        assert!(matches!(&actions[..], [Action::Unload { model_id, .. }] if model_id == "llm-a"));
    }

    #[test]
    fn cpu_only_models_take_no_gpu_slot() {
        // One GPU slot, taken by an LLM. A CPU-only ONNX speech model (tiny-voca) still loads
        // next to it even on a CUDA host, nothing is evicted, and it does not take a GPU slot.
        let mut speech = ticket(1, "tts-onnx", 0);
        speech.request.backend = enif_core::BackendPreference::Cuda;
        speech.request.model.engine = enif_core::ModelEngine::Onnx;
        speech.request.model.onnx = Some(enif_core::OnnxSpeechModel {
            family: enif_core::OnnxFamily::TinyVocaGerman,
            task: enif_core::OnnxTask::Speech,
            voices: vec!["F2".into()],
            sample_rate: 24_000,
            accent: false,
            g2p_path: None,
            vocoder_path: None,
            phonemizer_dir: None,
            config_path: None,
            decoder_path: None,
            preprocessor_path: None,
            vocab_path: None,
            multilingual: None,
            companion_bytes: 0,
        });
        speech.request.preset.cuda_device = Some("GPU-ignored".into());
        let inner = scheduler_with(
            vec![("llm-a", entry(ModelPhase::Ready, 0, 16 * GIB))],
            vec![speech],
            limits(1, Some(24 * GIB)),
        );
        let mut actions = Vec::new();
        let mut st = inner.lock();
        inner.plan_locked(&mut st, &mut actions);
        assert_eq!(
            st.models["llm-a"].phase,
            ModelPhase::Ready,
            "LLM stays loaded"
        );
        assert!(
            matches!(&actions[..], [Action::Load { model_id, request, .. }]
            if model_id == "tts-onnx" && request.preset.cuda_device.is_none() && request.vram_bytes == 0)
        );
        assert!(st.models["tts-onnx"].cpu_only);
        assert_eq!(
            st.models.values().filter(|e| !e.cpu_only).count(),
            1,
            "only the LLM counts against the slot limit"
        );
    }

    #[test]
    fn gpu_capable_onnx_models_use_gpu_slot_and_fall_back_to_cpu_when_forced() {
        let make_parakeet = |vram_bytes: u64, gpu_layers: Option<u32>| {
            let mut t = ticket(1, "parakeet-tdt", vram_bytes);
            t.request.backend = enif_core::BackendPreference::Cuda;
            t.request.model.engine = enif_core::ModelEngine::Onnx;
            t.request.model.total_bytes = 600 * 1024 * 1024;
            t.request.model.onnx = Some(enif_core::OnnxSpeechModel {
                family: enif_core::OnnxFamily::ParakeetTdt,
                task: enif_core::OnnxTask::Transcription,
                voices: Vec::new(),
                sample_rate: 16_000,
                accent: false,
                g2p_path: None,
                vocoder_path: None,
                phonemizer_dir: None,
                config_path: None,
                decoder_path: None,
                preprocessor_path: None,
                vocab_path: None,
                multilingual: None,
                companion_bytes: 0,
            });
            t.request.preset.gpu_layers = gpu_layers;
            t
        };

        // 1. On GPU (default preset, CUDA backend): takes a GPU slot and counts toward VRAM,
        //    so with 1 GPU slot occupied by an idle LLM it triggers eviction of the LLM.
        let est = estimate_slot_vram_bytes(
            &make_parakeet(0, None).request.model,
            &LoadPreset::default(),
            enif_core::BackendPreference::Cuda,
            24 * GIB,
            64 * GIB,
        );
        assert!(
            est > 1_000_000_000,
            "expected ~1.45 GiB VRAM estimate, got {est}"
        );
        let inner = scheduler_with(
            vec![("llm-a", entry(ModelPhase::Ready, 0, 16 * GIB))],
            vec![make_parakeet(est, None)],
            limits(1, Some(24 * GIB)),
        );
        let mut actions = Vec::new();
        let mut st = inner.lock();
        inner.plan_locked(&mut st, &mut actions);
        assert_eq!(
            st.models["llm-a"].phase,
            ModelPhase::Unloading,
            "GPU-capable ONNX model uses a GPU slot and evicts idle LLM when slot limit is 1"
        );
        assert!(matches!(&actions[..], [Action::Unload { model_id, .. }] if model_id == "llm-a"));
        drop(st);

        // 2. Forced to CPU (`gpu_layers == Some(0)`): takes 0 VRAM and 0 GPU slots, loads next to LLM.
        let inner_cpu = scheduler_with(
            vec![("llm-a", entry(ModelPhase::Ready, 0, 16 * GIB))],
            vec![make_parakeet(est, Some(0))],
            limits(1, Some(24 * GIB)),
        );
        let mut actions = Vec::new();
        let mut st = inner_cpu.lock();
        inner_cpu.plan_locked(&mut st, &mut actions);
        assert_eq!(st.models["llm-a"].phase, ModelPhase::Ready);
        assert!(
            matches!(&actions[..], [Action::Load { model_id, request, .. }]
            if model_id == "parakeet-tdt" && request.vram_bytes == 0)
        );
        assert!(st.models["parakeet-tdt"].cpu_only);
        assert_eq!(st.models.values().filter(|e| !e.cpu_only).count(), 1);
    }

    #[test]
    fn distributed_rpc_model_admits_on_local_vram_share_without_evicting_pinned() {
        let mut t = ticket(1, "big-70b-rpc", 40 * GIB);
        t.request.model.total_bytes = 32 * GIB;
        t.request.preset.rpc_servers = vec!["10.0.0.2:50052".into()];
        let local_share = planned_local_vram_bytes(
            &t.request.model,
            &t.request.preset,
            t.request.backend,
            24 * GIB,
            32 * GIB,
        );
        let full_est =
            enif_core::estimate_model_vram(&t.request.model, &t.request.preset, 24 * GIB, 32 * GIB);
        assert_eq!(full_est.distributed_nodes, 2);
        assert_eq!(Some(local_share), full_est.local_vram_required_bytes);
        assert!(local_share < 22 * GIB, "local share={local_share}");
        assert!(full_est.total_required_bytes > 24 * GIB);

        // Even if the ticket initially carried the full undivided total, adapt() scales it down
        // to the local share, admits next to pinned Whisper (2 GiB), and sets launch_limit to
        // remaining local room (22 GiB).
        let inner = scheduler_with(
            vec![("whisper", pinned_entry(ModelPhase::Ready, 0, 2 * GIB))],
            vec![t],
            limits(2, Some(24 * GIB)),
        );
        let mut st = inner.lock();
        let mut actions = Vec::new();
        inner.plan_locked(&mut st, &mut actions);
        assert_eq!(st.models["whisper"].phase, ModelPhase::Ready);
        let [
            Action::Load {
                model_id, request, ..
            },
        ] = actions.as_slice()
        else {
            panic!("expected distributed load, got {} actions", actions.len());
        };
        assert_eq!(model_id, "big-70b-rpc");
        assert!(request.vram_bytes <= 22 * GIB);
        assert_eq!(request.launch_limit, Some(22 * GIB));
    }

    #[test]
    fn single_node_planned_local_vram_matches_estimate_slot_vram_bytes() {
        let model = ticket(1, "small-7b", 0).request.model;
        let preset = LoadPreset::default();
        let backend = enif_core::BackendPreference::Cuda;
        assert_eq!(
            planned_local_vram_bytes(&model, &preset, backend, 24 * GIB, 32 * GIB),
            estimate_slot_vram_bytes(&model, &preset, backend, 24 * GIB, 32 * GIB)
        );
    }

    fn cpu_only_onnx_ticket(id: u64, model_id: &str) -> Ticket {
        let mut t = ticket(id, model_id, 0);
        t.request.backend = enif_core::BackendPreference::Cuda;
        t.request.model.engine = enif_core::ModelEngine::Onnx;
        t.request.model.onnx = Some(enif_core::OnnxSpeechModel {
            family: enif_core::OnnxFamily::TinyVocaGerman,
            task: enif_core::OnnxTask::Speech,
            voices: vec!["F2".into()],
            sample_rate: 24_000,
            accent: false,
            g2p_path: None,
            vocoder_path: None,
            phonemizer_dir: None,
            config_path: None,
            decoder_path: None,
            preprocessor_path: None,
            vocab_path: None,
            multilingual: None,
            companion_bytes: 0,
        });
        t
    }

    #[test]
    fn head_of_line_blocks_gpu_model_but_allows_cpu_only_bypass() {
        let inner = scheduler_with(
            vec![("busy", entry(ModelPhase::Ready, 1, 20 * GIB))],
            vec![
                ticket(1, "big", 20 * GIB),
                ticket(2, "small-gpu", GIB),
                cpu_only_onnx_ticket(3, "tts-cpu"),
            ],
            limits(4, Some(24 * GIB)),
        );
        let mut actions = Vec::new();
        let mut st = inner.lock();
        inner.plan_locked(&mut st, &mut actions);
        assert_eq!(st.models["busy"].phase, ModelPhase::Draining);
        assert!(
            !st.models.contains_key("small-gpu"),
            "GPU request must still wait behind HoL"
        );
        assert!(
            st.models.contains_key("tts-cpu"),
            "CPU-only request bypasses blocked HoL"
        );
        assert!(st.models["tts-cpu"].cpu_only);
        assert!(matches!(
            &actions[..],
            [Action::Load { model_id, .. }] if model_id == "tts-cpu"
        ));
    }

    #[test]
    fn head_of_line_allows_different_free_cuda_device_without_stealing_capacity() {
        if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some() {
            return;
        }
        let gpus: Vec<enif_hw::GpuInfo> = [0, 1]
            .into_iter()
            .map(|index| enif_hw::GpuInfo {
                index,
                name: format!("Card {index}"),
                vendor: enif_hw::GpuVendor::Nvidia,
                vram_total_bytes: 24 * GIB,
                vram_free_bytes: 24 * GIB,
                vram_used_bytes: 0,
                vram_budget_bytes: 24 * GIB,
                is_integrated: false,
                is_unified_memory: false,
                supported_backends: vec![enif_core::BackendPreference::Cuda],
                details: enif_hw::GpuDetails {
                    cuda_uuid: Some(format!("GPU-{index}")),
                    ..Default::default()
                },
            })
            .collect();

        let mut busy = entry(ModelPhase::Ready, 1, 16 * GIB);
        busy.device = Some("GPU-0".into());

        let mut hol = ticket(1, "hol-gpu0", 16 * GIB);
        hol.request.backend = enif_core::BackendPreference::Cuda;
        hol.request.preset.cuda_device = Some("GPU-0".into());
        hol.request.hw.gpus = gpus.clone();

        let mut other = ticket(2, "other-gpu1", 8 * GIB);
        other.request.backend = enif_core::BackendPreference::Cuda;
        other.request.preset.cuda_device = Some("GPU-1".into());
        other.request.hw.gpus = gpus;

        let inner = scheduler_with(
            vec![("busy", busy)],
            vec![hol, other],
            limits(2, Some(44 * GIB)),
        );
        let mut actions = Vec::new();
        let mut st = inner.lock();
        inner.plan_locked(&mut st, &mut actions);
        assert_eq!(st.models["busy"].phase, ModelPhase::Draining);
        assert!(
            !st.models.contains_key("hol-gpu0"),
            "HoL still waits for busy model on GPU-0"
        );
        assert!(
            matches!(&actions[..], [Action::Load { model_id, .. }] if model_id == "other-gpu1"),
            "request on free GPU-1 bypasses HoL blocked on GPU-0"
        );
    }

    #[test]
    fn abandoned_last_waiter_cancels_loading_user_model_but_shared_waiter_keeps_it_alive() {
        let mut loading = entry(ModelPhase::Loading, 0, GIB);
        let token = loading.cancel.clone();
        loading.purpose = Purpose::User;
        let inner = scheduler_with(
            vec![("m", loading)],
            vec![ticket(1, "m", GIB), ticket(2, "m", GIB)],
            limits(2, None),
        );

        // Dropping the first of two waiters must NOT cancel the load.
        drop(TicketGuard {
            inner: Arc::clone(&inner),
            id: Some(1),
        });
        assert!(!token.is_cancelled());
        assert_eq!(inner.lock().models["m"].phase, ModelPhase::Loading);

        // Dropping the last waiter cancels the load immediately.
        drop(TicketGuard {
            inner: Arc::clone(&inner),
            id: Some(2),
        });
        assert!(token.is_cancelled());
        assert_eq!(inner.lock().models["m"].phase, ModelPhase::Unloading);
    }

    #[tokio::test]
    async fn unloading_a_loading_model_cancels_its_token() {
        let loading = entry(ModelPhase::Loading, 0, GIB);
        let token = loading.cancel.clone();
        let inner = scheduler_with(vec![("m", loading)], Vec::new(), limits(2, None));
        let scheduler = Scheduler { inner };
        scheduler.unload("m").await.expect("unload loading model");
        assert!(token.is_cancelled());
        assert_eq!(
            scheduler.inner.lock().models["m"].phase,
            ModelPhase::Unloading
        );
    }

    #[tokio::test]
    async fn unloading_when_idle_waits_for_running_requests_and_keeps_new_ones_queued() {
        let inner = scheduler_with(
            vec![("m", entry(ModelPhase::Ready, 0, GIB))],
            Vec::new(),
            limits(2, None),
        );
        let scheduler = Scheduler { inner };
        // Holds the load for the waiting request at its first step, so it cannot fail here for
        // lack of a runtime.
        let (release, held) = std::sync::mpsc::channel::<()>();
        let held = Mutex::new(held);
        scheduler.set_hardware_probe(Arc::new(move || {
            let _ = held.lock().map(|held| held.recv());
            enif_hw::detect_hardware()
        }));
        let running = scheduler.try_acquire_loaded("m").expect("model is ready");

        let retiring = scheduler.clone();
        let unload = tokio::spawn(async move { retiring.unload_when_idle("m", PATIENCE).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!unload.is_finished(), "a request is still running");
        assert_eq!(
            scheduler.inner.lock().models["m"].phase,
            ModelPhase::Draining
        );
        assert!(
            scheduler.try_acquire_loaded("m").is_none(),
            "no new request may join a model that is about to go"
        );
        // Another planning pass must not make the model available again.
        scheduler.inner.plan_and_notify();
        assert_eq!(
            scheduler.inner.lock().models["m"].phase,
            ModelPhase::Draining
        );
        scheduler.inner.lock().queue.push_back(ticket(7, "m", GIB));

        drop(running);
        let unloaded = tokio::time::timeout(Duration::from_secs(5), unload)
            .await
            .expect("unloads once the request is done")
            .expect("no panic");
        assert!(unloaded);
        {
            let st = scheduler.inner.lock();
            assert!(
                st.queue.iter().all(|t| t.failure.is_none()),
                "the waiting request must not fail"
            );
            let reloading = &st.models["m"];
            assert_eq!(reloading.phase, ModelPhase::Loading);
            assert!(!reloading.retiring, "loads again for the waiting request");
            assert_eq!(reloading.requested, Some(LoadPreset::default()));
        }
        drop(release);
    }

    #[tokio::test]
    async fn unloading_when_idle_gives_up_on_an_endless_request() {
        let inner = scheduler_with(
            vec![("m", entry(ModelPhase::Ready, 0, GIB))],
            Vec::new(),
            limits(2, None),
        );
        let scheduler = Scheduler { inner };
        let _endless = scheduler.try_acquire_loaded("m").expect("model is ready");
        let unloaded = tokio::time::timeout(
            Duration::from_secs(5),
            scheduler.unload_when_idle("m", Duration::from_millis(50)),
        )
        .await
        .expect("must not wait forever");
        assert!(!unloaded);
        assert!(
            scheduler.try_acquire_loaded("m").is_some(),
            "the model serves other requests again"
        );

        // The same when the caller stops waiting, for example because the user pressed Stop.
        let abandoned = tokio::time::timeout(
            Duration::from_millis(50),
            scheduler.unload_when_idle("m", PATIENCE),
        );
        assert!(abandoned.await.is_err());
        assert!(!scheduler.is_coming_back("m"));
        assert!(scheduler.try_acquire_loaded("m").is_some());
    }

    #[test]
    fn a_model_only_comes_back_when_it_loads_or_is_retired_for_a_moment() {
        let mut retired = entry(ModelPhase::Unloading, 0, GIB);
        retired.retiring = true;
        let mut failing = entry(ModelPhase::Loading, 0, GIB);
        failing.requested = Some(LoadPreset::default());
        let inner = scheduler_with(
            vec![
                ("loading", failing),
                ("retired", retired),
                ("unloaded", entry(ModelPhase::Unloading, 0, GIB)),
                ("busy", entry(ModelPhase::Ready, 1, GIB)),
            ],
            vec![ticket(1, "queued", GIB)],
            limits(4, None),
        );
        let scheduler = Scheduler { inner };
        assert!(scheduler.is_coming_back("loading"));
        assert!(scheduler.is_coming_back("retired"));
        assert!(
            !scheduler.is_coming_back("unloaded"),
            "an operator's unload must stay one"
        );
        assert!(!scheduler.is_coming_back("unknown"));

        assert!(scheduler.is_wanted("busy"));
        assert!(scheduler.is_wanted("queued"));
        assert!(!scheduler.is_wanted("unloaded"));

        // Pinning also counts for a load that is still running.
        scheduler.set_pinned("loading", true);
        assert!(
            scheduler
                .requested_preset("loading")
                .is_some_and(|p| p.keep_loaded)
        );
    }

    #[tokio::test]
    async fn unloading_when_idle_cancels_a_load_without_failing_its_waiters() {
        let loading = entry(ModelPhase::Loading, 0, GIB);
        let token = loading.cancel.clone();
        let inner = scheduler_with(
            vec![("m", loading)],
            vec![ticket(1, "m", GIB)],
            limits(2, None),
        );
        let scheduler = Scheduler { inner };
        assert!(scheduler.unload_when_idle("unknown", PATIENCE).await);

        let retiring = scheduler.clone();
        let unload = tokio::spawn(async move { retiring.unload_when_idle("m", PATIENCE).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(token.is_cancelled());
        assert!(!unload.is_finished(), "the load has not ended yet");
        {
            // What the cancelled load does when it ends.
            let mut st = scheduler.inner.lock();
            st.models.remove("m");
            assert!(st.queue[0].failure.is_none());
            st.queue.clear();
        }
        scheduler.inner.plan_and_notify();
        assert!(
            tokio::time::timeout(Duration::from_secs(5), unload)
                .await
                .expect("returns once the load is gone")
                .expect("no panic")
        );
    }

    #[test]
    fn a_load_that_ends_early_only_fails_requests_for_the_same_settings() {
        let trial = LoadPreset {
            mlx_kv_bits: Some(4),
            ..LoadPreset::default()
        };
        let loading = |requested: &LoadPreset| ModelEntry {
            requested: Some(requested.clone()),
            ..entry(ModelPhase::Loading, 0, GIB)
        };
        let inner = scheduler_with(
            Vec::new(),
            vec![ticket(1, "m", GIB), ticket(2, "unrelated", GIB)],
            limits(2, None),
        );
        let mut st = inner.lock();
        let failed = |st: &State| st.queue.iter().filter(|t| t.failure.is_some()).count();

        // A trial of auto-tune runs out of memory while a request waits for the saved settings.
        st.models.insert("m".into(), loading(&trial));
        st.load_ended("m", 1, &RuntimeError::SlotNotFound("m".into()));
        assert!(!st.models.contains_key("m"));
        assert_eq!(failed(&st), 0, "the request asked for other settings");

        // The load is cancelled while a request waits for the same settings.
        st.models
            .insert("m".into(), loading(&LoadPreset::default()));
        st.load_ended("m", 1, &RuntimeError::Cancelled("m".into()));
        assert!(!st.models.contains_key("m"));
        assert_eq!(failed(&st), 0, "it is planned again");

        // The load the request asked for fails.
        st.models
            .insert("m".into(), loading(&LoadPreset::default()));
        st.load_ended("m", 1, &RuntimeError::SlotNotFound("m".into()));
        assert!(st.queue[0].failure.is_some());
        assert!(st.queue[1].failure.is_none(), "another model's request");
    }

    #[test]
    fn admitted_requests_count_finished_ones_but_not_idle_checks() {
        let mut idle = entry(ModelPhase::Ready, 0, GIB);
        idle.last_used = Instant::now()
            .checked_sub(Duration::from_secs(60))
            .expect("uptime is over a minute");
        let inner = scheduler_with(vec![("m", idle)], Vec::new(), limits(2, None));
        let scheduler = Scheduler { inner };
        drop(scheduler.probe("m").expect("idle model can be checked"));
        assert_eq!(scheduler.admitted_requests(), 0);
        drop(scheduler.try_acquire_loaded("m").expect("model is ready"));
        assert_eq!(scheduler.admitted_requests(), 1);
    }

    #[tokio::test]
    async fn priority_ordering_and_per_client_queue_cap() {
        let scheduler = Scheduler::new(RuntimeManager::new());
        let hw = enif_hw::detect_hardware();
        let mut config = AppConfig::default();
        config.server.max_loaded_models = 1;
        config.server.max_queue_length = 6; // Default per-client cap = 6 / 2 = 3.
        config.server.max_queue_per_client = None;
        config.server.queue_timeout_secs = 30;
        {
            let mut st = scheduler.inner.lock();
            st.models
                .insert("busy".into(), entry(ModelPhase::Ready, 1, GIB));
        }

        let m_low = ticket(0, "low-1", GIB).request.model;
        let m_norm1 = ticket(0, "norm-1", GIB).request.model;
        let m_high1 = ticket(0, "high-1", GIB).request.model;
        let m_high2 = ticket(0, "high-2", GIB).request.model;
        let m_norm2 = ticket(0, "norm-2", GIB).request.model;

        let s1 = scheduler.clone();
        let c1 = config.clone();
        let h1 = hw.clone();
        let t1 = tokio::spawn(async move {
            s1.acquire_with_options(
                &m_low,
                LoadPreset::default(),
                &c1,
                &h1,
                Some("alice".into()),
                RequestPriority::Low,
            )
            .await
        });
        tokio::task::yield_now().await;
        let s2 = scheduler.clone();
        let c2 = config.clone();
        let h2 = hw.clone();
        let t2 = tokio::spawn(async move {
            s2.acquire_with_options(
                &m_norm1,
                LoadPreset::default(),
                &c2,
                &h2,
                Some("alice".into()),
                RequestPriority::Normal,
            )
            .await
        });
        tokio::task::yield_now().await;
        let s3 = scheduler.clone();
        let c3 = config.clone();
        let h3 = hw.clone();
        let t3 = tokio::spawn(async move {
            s3.acquire_with_options(
                &m_high1,
                LoadPreset::default(),
                &c3,
                &h3,
                Some("alice".into()),
                RequestPriority::High,
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(30)).await;

        // 4th request from "alice" hits default per-client cap of 3.
        let m_extra = ticket(0, "alice-extra", GIB).request.model;
        let err = scheduler
            .acquire_with_options(
                &m_extra,
                LoadPreset::default(),
                &config,
                &hw,
                Some("alice".into()),
                RequestPriority::High,
            )
            .await;
        assert!(matches!(err, Err(ScheduleError::QueueFull(_))));

        // Another client ("bob") can still enqueue high & normal requests.
        let s4 = scheduler.clone();
        let c4 = config.clone();
        let h4 = hw.clone();
        let t4 = tokio::spawn(async move {
            s4.acquire_with_options(
                &m_high2,
                LoadPreset::default(),
                &c4,
                &h4,
                Some("bob".into()),
                RequestPriority::High,
            )
            .await
        });
        tokio::task::yield_now().await;
        let s5 = scheduler.clone();
        let c5 = config.clone();
        let h5 = hw.clone();
        let t5 = tokio::spawn(async move {
            s5.acquire_with_options(
                &m_norm2,
                LoadPreset::default(),
                &c5,
                &h5,
                Some("bob".into()),
                RequestPriority::Normal,
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(30)).await;

        let snap = scheduler.snapshot();
        let ids: Vec<&str> = snap.queue.iter().map(|q| q.model_id.as_str()).collect();
        assert_eq!(ids, vec!["high-1", "high-2", "norm-1", "norm-2", "low-1"]);
        let positions: Vec<usize> = snap.queue.iter().map(|q| q.position).collect();
        assert_eq!(positions, vec![1, 2, 3, 4, 5]);
        let clients: Vec<Option<&str>> = snap.queue.iter().map(|q| q.client.as_deref()).collect();
        assert_eq!(
            clients,
            vec![
                Some("alice"),
                Some("bob"),
                Some("alice"),
                Some("bob"),
                Some("alice")
            ]
        );

        // Some(0) disables the per-client cap.
        config.server.max_queue_per_client = Some(0);
        let s6 = scheduler.clone();
        let c6 = config.clone();
        let h6 = hw.clone();
        let t6 = tokio::spawn(async move {
            s6.acquire_with_options(
                &m_extra,
                LoadPreset::default(),
                &c6,
                &h6,
                Some("alice".into()),
                RequestPriority::Low,
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(scheduler.snapshot().queue.len(), 6);

        t1.abort();
        t2.abort();
        t3.abort();
        t4.abort();
        t5.abort();
        t6.abort();
    }

    #[test]
    fn snapshot_queue_eta_and_retry_after_secs() {
        let mut active = entry(ModelPhase::Loading, 0, 8 * GIB);
        active.placement.profile.load_ms = 10_000;

        let t_a = ticket(1, "a", 8 * GIB);
        let t_b1 = ticket(2, "b", 8 * GIB);
        let t_b2 = ticket(3, "b", 8 * GIB);
        let t_c = ticket(4, "c", 8 * GIB);
        let key_b = t_b1.request.key(None);
        let key_c = t_c.request.key(None);

        let inner = scheduler_with(
            vec![("a", active)],
            vec![t_a, t_b1, t_b2, t_c],
            limits(2, None),
        );
        {
            let mut st = inner.lock();
            st.knowledge.profiles.insert(
                key_b,
                Profile {
                    load_ms: 5_000,
                    ..Default::default()
                },
            );
            st.knowledge.profiles.insert(
                key_c,
                Profile {
                    load_ms: 4_000,
                    ..Default::default()
                },
            );
            // Set last: building the tickets above scans the hardware, which can take seconds.
            st.models.get_mut("a").expect("active model").load_started =
                Some(Instant::now() - Duration::from_secs(3));
        }
        let scheduler = Scheduler { inner };
        let snap = scheduler.snapshot();
        assert_eq!(snap.queue.len(), 4);
        let e0 = snap.queue[0].estimated_wait_ms.expect("active ETA");
        let e1 = snap.queue[1].estimated_wait_ms.expect("b#1 ETA");
        let e2 = snap.queue[2].estimated_wait_ms.expect("b#2 ETA");
        let e3 = snap.queue[3].estimated_wait_ms.expect("c ETA");
        assert!((6_000..=7_500).contains(&e0), "e0={e0}");
        assert_eq!(e1, e2, "waiters for the same model share one load ETA");
        assert!(e1 >= e0 + 4_500 && e1 <= e0 + 5_500, "e1={e1}, e0={e0}");
        assert!(e3 >= e1 + 3_500 && e3 <= e1 + 4_500, "e3={e3}, e1={e1}");

        let retry = scheduler.retry_after_secs();
        assert!((2..=30).contains(&retry));
        assert!(retry >= 7, "retry={retry}");

        // Empty scheduler clamps to 2s.
        let empty = Scheduler::new(RuntimeManager::new());
        assert_eq!(empty.retry_after_secs(), 2);
    }

    #[test]
    fn mlx_oom_detection_and_reduce_memory() {
        assert!(is_oom("kIOGPUCommandBufferCallbackErrorOutOfMemory"));
        assert!(is_oom("metal::buffer allocation failed"));
        assert!(is_oom("insufficient memory available"));
        assert!(is_oom("Out of memory"));

        let mut r = ticket(1, "mlx-qwen", 8 * GIB).request;
        r.model.engine = enif_core::ModelEngine::Mlx;
        r.backend = enif_core::BackendPreference::Metal;
        r.preset.mlx_kv_bits = None;
        r.preset.mlx_cache_limit_mib = Some(1024);

        assert!(r.reduce_memory());
        assert_eq!(r.preset.mlx_kv_bits, Some(4));
        assert_eq!(r.preset.mlx_cache_limit_mib, Some(1024));

        assert!(r.reduce_memory());
        assert_eq!(r.preset.mlx_cache_limit_mib, Some(512));

        assert!(r.reduce_memory());
        assert_eq!(r.preset.mlx_cache_limit_mib, Some(256));

        assert!(!r.reduce_memory());
        assert_eq!(r.preset.mlx_cache_limit_mib, Some(256));
    }
}
