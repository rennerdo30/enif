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
use enif_hw::HardwareSnapshot;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::Notify;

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
    pub model_id: String,
    pub phase: ModelPhase,
    pub in_flight: usize,
    pub vram_bytes: u64,
    #[serde(default)]
    pub pinned: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedRequest {
    pub model_id: String,
    pub waiting_ms: u64,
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
    queue_timeout: Duration,
}

impl Limits {
    fn from_config(config: &AppConfig, hw: &HardwareSnapshot) -> Self {
        let total_vram = hw.total_vram_bytes();
        Self {
            max_loaded: config.server.max_loaded_models.max(1),
            vram_budget: (config.server.vram_aware_scheduling && total_vram > 0)
                .then(|| total_vram / PERCENT * VRAM_BUDGET_PERCENT),
            max_queue: config.server.max_queue_length.max(1),
            queue_timeout: Duration::from_secs(config.server.queue_timeout_secs.max(1)),
        }
    }

    fn fits(&self, active: usize, pinned: usize, used_vram: u64, needed_vram: u64) -> bool {
        // Pinned utility models (e.g. Whisper STT, embeddings) never starve on-demand slots on
        // count alone, while their VRAM still counts toward the shared GPU budget.
        let max_slots = self.max_loaded.max(pinned.saturating_add(1));
        if active + 1 > max_slots {
            return false;
        }
        let evictable = active.saturating_sub(pinned);
        match self.vram_budget {
            // Once no evictable models remain, allow the load to proceed (so CPU/MoE offload or
            // partial GPU placement can run alongside pinned slots instead of deadlocking).
            Some(budget) => evictable == 0 || used_vram.saturating_add(needed_vram) <= budget,
            None => true,
        }
    }
}

struct ModelEntry {
    phase: ModelPhase,
    generation: u64,
    in_flight: usize,
    vram_bytes: u64,
    pinned: bool,
    upstream: Option<String>,
    last_used: Instant,
    /// Requests that were already waiting when this model became ready. While any of them is
    /// still queued the model is not a swap victim, so one load serves the whole batch.
    batch: HashSet<u64>,
}

#[derive(Clone)]
struct LoadRequest {
    model: LocalModel,
    preset: LoadPreset,
    config: AppConfig,
    hw: HardwareSnapshot,
    vram_bytes: u64,
}

struct Ticket {
    id: u64,
    model_id: String,
    enqueued: Instant,
    request: LoadRequest,
    failure: Option<String>,
}

struct State {
    models: HashMap<String, ModelEntry>,
    queue: VecDeque<Ticket>,
    next_id: u64,
    limits: Limits,
}

enum Action {
    Load {
        model_id: String,
        generation: u64,
        request: Box<LoadRequest>,
    },
    Unload {
        model_id: String,
        generation: u64,
    },
}

struct Inner {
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
        self.inner.lock().queue.retain(|t| t.id != id);
        if tokio::runtime::Handle::try_current().is_ok() {
            self.inner.plan_and_notify();
        }
    }
}

/// Admission of one request to a loaded model. The slot counts as busy until the lease drops;
/// keep it alive for the whole request, including streamed responses.
pub struct Lease {
    inner: Arc<Inner>,
    model_id: String,
    generation: u64,
    upstream: String,
}

impl Lease {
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
                entry.last_used = Instant::now();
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
                state: Mutex::new(State {
                    models: HashMap::new(),
                    queue: VecDeque::new(),
                    next_id: 1,
                    limits: Limits {
                        max_loaded: defaults.server.max_loaded_models,
                        vram_budget: None,
                        max_queue: defaults.server.max_queue_length,
                        queue_timeout: Duration::from_secs(defaults.server.queue_timeout_secs),
                    },
                }),
                notify: Notify::new(),
                hardware_probe: Mutex::new(None),
            }),
        }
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
                estimate_slot_vram_bytes(
                    model,
                    &preset,
                    backend,
                    limits.vram_budget.unwrap_or_else(|| hw.total_vram_bytes()),
                    hw.ram_available_bytes,
                )
            });
        let request = LoadRequest {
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
                        let id = st.next_id;
                        st.next_id += 1;
                        st.queue.push_back(Ticket {
                            id,
                            model_id: model_id.clone(),
                            enqueued: Instant::now(),
                            request: request.clone(),
                            failure: None,
                        });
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

    /// Model id of any admitting slot (for requests that name no model).
    pub fn any_ready_model(&self) -> Option<String> {
        let st = self.inner.lock();
        st.models
            .iter()
            .filter(|(_, e)| e.phase == ModelPhase::Ready)
            .max_by_key(|(_, e)| e.last_used)
            .map(|(id, _)| id.clone())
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
            match st.models.get_mut(model_id) {
                Some(e) if e.phase == ModelPhase::Loading => {
                    e.phase = ModelPhase::Unloading;
                    return Ok(());
                }
                Some(e) => {
                    e.phase = ModelPhase::Unloading;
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
            }
        }
        self.inner.plan_and_notify();
        result
    }

    pub async fn unload_all(&self) {
        let ids: Vec<String> = self
            .inner
            .runtime
            .list_slots()
            .await
            .into_iter()
            .map(|s| s.model_id)
            .collect();
        for id in ids {
            let _ = self.unload(&id).await;
        }
    }

    /// Updates the pinned (`keep_loaded`) flag of a currently scheduled model without reloading it.
    pub fn set_pinned(&self, model_id: &str, pinned: bool) {
        let changed = {
            let mut st = self.inner.lock();
            if let Some(entry) = st.models.get_mut(model_id)
                && entry.pinned != pinned
            {
                entry.pinned = pinned;
                true
            } else {
                false
            }
        };
        if changed {
            self.inner.plan_and_notify();
        }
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
            })
            .collect();
        models.sort_by(|a, b| a.model_id.cmp(&b.model_id));
        SchedulerSnapshot {
            models,
            queue: st
                .queue
                .iter()
                .map(|t| QueuedRequest {
                    model_id: t.model_id.clone(),
                    waiting_ms: u64::try_from(now.duration_since(t.enqueued).as_millis())
                        .unwrap_or(u64::MAX),
                })
                .collect(),
            vram_budget_bytes: st.limits.vram_budget,
            max_loaded_models: st.limits.max_loaded,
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
        let entry = st.models.get_mut(model_id)?;
        if entry.phase != ModelPhase::Ready {
            return None;
        }
        let upstream = entry.upstream.clone()?;
        entry.in_flight += 1;
        entry.last_used = Instant::now();
        Some(Lease {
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

    fn plan_locked(&self, st: &mut State, actions: &mut Vec<Action>) {
        // Draining marks are recomputed from the current queue on every pass.
        for entry in st.models.values_mut() {
            if entry.phase == ModelPhase::Draining {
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
        for (model_id, request) in pending {
            if !wanted_earlier.insert(model_id.clone()) {
                continue;
            }
            if st.models.contains_key(&model_id) {
                // Loading, ready (waiter is about to be admitted) or unloading: nothing to plan yet.
                continue;
            }
            let active = st.models.len();
            let pinned_count = st.models.values().filter(|e| e.pinned).count();
            let used: u64 = st.models.values().map(|e| e.vram_bytes).sum();
            if limits.fits(active, pinned_count, used, request.vram_bytes) {
                let generation = st.next_id;
                st.next_id += 1;
                st.models.insert(
                    model_id.clone(),
                    ModelEntry {
                        phase: ModelPhase::Loading,
                        generation,
                        in_flight: 0,
                        vram_bytes: request.vram_bytes,
                        pinned: request.preset.keep_loaded,
                        upstream: None,
                        last_used: Instant::now(),
                        batch: HashSet::new(),
                    },
                );
                tracing::info!("Scheduling load of '{model_id}'");
                actions.push(Action::Load {
                    model_id,
                    generation,
                    request: Box::new(request),
                });
                continue;
            }

            let mut candidates: Vec<(&String, &ModelEntry)> = st
                .models
                .iter()
                .filter(|(id, e)| {
                    e.phase == ModelPhase::Ready
                        && !e.pinned
                        && !wanted_earlier.contains(*id)
                        && e.batch.is_disjoint(&queued_ids)
                })
                .collect();
            candidates.sort_by_key(|(id, e)| {
                (
                    e.in_flight > 0,
                    waiting_per_model.get(*id).copied().unwrap_or(0),
                    e.last_used,
                )
            });
            let mut victims = Vec::new();
            let (mut active_after, mut used_after) = (active, used);
            for (id, entry) in candidates {
                if limits.fits(active_after, pinned_count, used_after, request.vram_bytes) {
                    break;
                }
                victims.push(id.clone());
                active_after -= 1;
                used_after = used_after.saturating_sub(entry.vram_bytes);
            }
            if limits.fits(active_after, pinned_count, used_after, request.vram_bytes) {
                for id in victims {
                    if let Some(entry) = st.models.get_mut(&id) {
                        if entry.in_flight == 0 {
                            tracing::info!("Unloading '{id}' to make room for '{model_id}'");
                            entry.phase = ModelPhase::Unloading;
                            actions.push(Action::Unload {
                                model_id: id,
                                generation: entry.generation,
                            });
                        } else {
                            entry.phase = ModelPhase::Draining;
                        }
                    }
                }
            }
            // Head of line: later requests must not take the capacity being freed for this one.
            break;
        }
    }

    fn spawn_action(self: Arc<Self>, action: Action) {
        tokio::spawn(async move {
            match action {
                Action::Load {
                    model_id,
                    generation,
                    request,
                } => self.run_load(model_id, generation, *request).await,
                Action::Unload {
                    model_id,
                    generation,
                } => self.run_unload(model_id, generation).await,
            }
        });
    }

    async fn run_load(self: Arc<Self>, model_id: String, generation: u64, request: LoadRequest) {
        let probe = self.hardware_probe.lock().ok().and_then(|g| g.clone());
        let hw = match probe {
            Some(probe) => tokio::task::spawn_blocking(move || probe())
                .await
                .unwrap_or(request.hw),
            None => request.hw,
        };
        let result = self
            .runtime
            .load_model(&request.model, request.preset, &request.config, &hw)
            .await;
        let mut unload_again = false;
        {
            let mut st = self.lock();
            let batch: HashSet<u64> = st
                .queue
                .iter()
                .filter(|t| t.model_id == model_id)
                .map(|t| t.id)
                .collect();
            match result {
                Ok(slot) => {
                    if !st.models.contains_key(&model_id) {
                        // Forgotten while loading (e.g. unload all): do not leave it running untracked.
                        unload_again = true;
                    } else if let Some(entry) = st.models.get_mut(&model_id)
                        && entry.generation == generation
                    {
                        if entry.phase == ModelPhase::Unloading {
                            unload_again = true;
                        } else {
                            entry.phase = ModelPhase::Ready;
                            entry.batch = batch;
                            entry.upstream = Some(slot.upstream_base_url());
                            if slot.estimated_vram_bytes > 0 {
                                entry.vram_bytes = slot.estimated_vram_bytes;
                            }
                            entry.last_used = Instant::now();
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!("Loading '{model_id}' failed: {err}");
                    if st
                        .models
                        .get(&model_id)
                        .is_some_and(|e| e.generation == generation)
                    {
                        st.models.remove(&model_id);
                    }
                    let msg = err.to_string();
                    for ticket in st.queue.iter_mut().filter(|t| t.model_id == model_id) {
                        ticket.failure = Some(msg.clone());
                    }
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
            phase,
            generation: 1,
            in_flight,
            vram_bytes: vram,
            pinned: false,
            upstream: Some("http://127.0.0.1:1".into()),
            last_used: Instant::now(),
            batch: HashSet::new(),
        }
    }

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
            request: LoadRequest {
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
}
