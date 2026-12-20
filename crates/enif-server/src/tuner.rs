//! Auto-tune: benchmarks a few load settings for one model and recommends the fastest.
//!
//! The saved preset runs first as the baseline. Then the micro-batch size is swept, the number of
//! MoE expert layers kept in system RAM is moved around what the baseline used, and the expert
//! cache is switched on or off. Every trial loads the model with its settings, warms it up and
//! measures prompt processing on a long prompt and generation of a short reply, straight against
//! the model's `llama-server` (so the runs never show up in statistics). Trials that do not fit
//! are recorded as failed. The run stops as soon as real requests arrive, and the model is put
//! back the way it was afterwards.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use enif_core::{GgufMetadata, LoadPreset, LocalModel, MoeOffloadAction, MoeOffloadMode};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Notify;

use crate::gateway::ServerState;

/// Micro-batch sizes tried for MoE models: large batches pay off when experts stream from RAM.
const MOE_MICRO_BATCHES: [u32; 3] = [512, 2048, 4096];
/// Micro-batch sizes tried for dense models.
const DENSE_MICRO_BATCHES: [u32; 3] = [512, 1024, 2048];
/// Changes to the number of expert layers in system RAM tried around the baseline.
const EXPERT_LAYER_STEPS: [i64; 3] = [-2, 2, 4];
/// Prompt length used to measure prompt processing (long enough for large micro-batches).
const TARGET_PROMPT_TOKENS: u32 = 4096;
const MIN_PROMPT_TOKENS: u32 = 256;
/// Tokens generated to measure reply speed.
const DECODE_TOKENS: u32 = 128;
/// Room left in the context next to the prompt and the reply.
const CONTEXT_MARGIN_TOKENS: u32 = 256;
const WARMUP_TOKENS: u32 = 8;
/// Measured runs per trial; the best one counts (the first may still warm caches).
const RUNS_PER_TRIAL: usize = 2;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// Generated prompt words per 10 tokens: the words are one token each in common tokenizers.
const WORDS_PER_TEN_TOKENS: u32 = 10;
/// Share (in percent) of the free context the prompt may use, in case a tokenizer splits the
/// words into more tokens.
const PROMPT_CONTEXT_PERCENT: u32 = 60;
/// Expert cache tried when the best setting had none: this share (percent) of the experts in RAM.
const TRY_CACHE_PERCENT: u64 = 10;
/// Smallest expert cache worth trying, MiB.
const MIN_TRY_CACHE_MIB: u64 = 512;
const BYTES_PER_MIB: u64 = 1024 * 1024;
/// Longest error text kept per trial.
const MAX_ERROR_CHARS: usize = 300;
const PROMPT_WORDS: [&str; 32] = [
    "river", "lantern", "copper", "orchard", "signal", "harbor", "meadow", "engine", "silver",
    "compass", "thunder", "garden", "window", "bridge", "canvas", "forest", "marble", "rocket",
    "valley", "anchor", "pepper", "castle", "winter", "planet", "ribbon", "summit", "mirror",
    "island", "violet", "timber", "candle", "falcon",
];
/// Multiplier and increment of the word-picking sequence (a plain LCG; only variety matters).
const LCG_MUL: u64 = 6_364_136_223_846_793_005;
const LCG_INC: u64 = 1_442_695_040_888_963_407;
const LCG_SHIFT: u32 = 33;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TunePhase {
    Running,
    Done,
    Stopped,
    Failed,
}

/// Why a run stopped early.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuneStop {
    Cancelled,
    OtherRequests,
}

/// One benchmarked configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuneTrial {
    pub preset: LoadPreset,
    pub baseline: bool,
    pub running: bool,
    /// Where the MoE experts ended up for this trial (`None` for dense models or before loading).
    pub moe_action: Option<MoeOffloadAction>,
    /// Expert cache in GPU memory, MiB.
    pub moe_cache_mib: Option<u32>,
    /// Permanently pinned hot MoE experts in GPU memory, MiB (Enif fork).
    #[serde(default)]
    pub moe_pin_mib: Option<u32>,
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    pub prompt_tokens: Option<u64>,
    pub error: Option<String>,
    /// Expert weights this trial kept in system RAM, MiB (sizes the expert cache to try).
    #[serde(default)]
    pub host_expert_mib: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuneStatus {
    pub model_id: String,
    pub phase: TunePhase,
    pub stop_reason: Option<TuneStop>,
    pub error: Option<String>,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    /// Trials expected in total (later stages are planned from earlier results).
    pub planned: usize,
    pub trials: Vec<TuneTrial>,
    /// Best compromise of prompt processing and reply speed, relative to the baseline.
    pub best_balanced: Option<usize>,
    /// Fastest reply generation.
    pub best_replies: Option<usize>,
    /// Fastest prompt processing.
    pub best_long_prompts: Option<usize>,
}

struct Job {
    status: Mutex<TuneStatus>,
    cancelled: AtomicBool,
    cancel: Notify,
}

impl Job {
    fn update(&self, f: impl FnOnce(&mut TuneStatus)) {
        if let Ok(mut s) = self.status.lock() {
            f(&mut s);
        }
    }

    fn snapshot(&self) -> Option<TuneStatus> {
        self.status.lock().ok().map(|s| s.clone())
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

/// Holds the current or last auto-tune run.
#[derive(Default)]
pub struct Tuner {
    job: Mutex<Option<Arc<Job>>>,
}

#[derive(Debug, thiserror::Error)]
pub enum TuneError {
    #[error("An auto-tune run is already in progress")]
    AlreadyRunning,
    #[error("The server is busy; auto-tune needs it idle")]
    Busy,
    #[error("No local model matches '{0}', or several do; use the full model id")]
    ModelNotFound(String),
    #[error("No finished auto-tune result with that number")]
    NoSuchTrial,
    #[error("{0}")]
    UnsupportedEngine(String),
}

/// Measurements of one trial.
struct Measured {
    moe_action: Option<MoeOffloadAction>,
    moe_cache_mib: Option<u32>,
    moe_pin_mib: Option<u32>,
    prefill_tps: f64,
    decode_tps: f64,
    prompt_tokens: Option<u64>,
    host_expert_mib: Option<u64>,
}

enum TrialOutcome {
    Measured(Measured),
    Failed(String),
    Stop(TuneStop),
}

impl Tuner {
    pub fn status(&self) -> Option<TuneStatus> {
        self.job
            .lock()
            .ok()
            .and_then(|j| j.clone())
            .and_then(|j| j.snapshot())
    }

    /// Starts a run for `model_id` with its saved preset as the baseline.
    pub async fn start(
        &self,
        state: &ServerState,
        model_id: &str,
    ) -> Result<TuneStatus, TuneError> {
        if self.status().is_some_and(|s| s.phase == TunePhase::Running) {
            return Err(TuneError::AlreadyRunning);
        }
        if server_busy(state, 0) {
            return Err(TuneError::Busy);
        }
        let model = {
            let models = state.models.read().await;
            crate::gateway::find_local_model(&models, model_id).cloned()
        }
        .ok_or_else(|| TuneError::ModelNotFound(model_id.to_string()))?;
        if model.engine == enif_core::ModelEngine::Mlx {
            return Err(TuneError::UnsupportedEngine(
                "Auto-tuning is currently supported for llama.cpp models only; MLX models are not yet supported.".to_string(),
            ));
        }
        let base = state.config.read().await.preset_for(&model.id);
        let is_moe = model.metadata.as_ref().is_some_and(GgufMetadata::is_moe);
        let status = TuneStatus {
            model_id: model.id.clone(),
            phase: TunePhase::Running,
            stop_reason: None,
            error: None,
            started_at: Utc::now(),
            finished_at: None,
            planned: planned_trials(is_moe, &base),
            trials: Vec::new(),
            best_balanced: None,
            best_replies: None,
            best_long_prompts: None,
        };
        let job = Arc::new(Job {
            status: Mutex::new(status.clone()),
            cancelled: AtomicBool::new(false),
            cancel: Notify::new(),
        });
        if let Ok(mut slot) = self.job.lock() {
            *slot = Some(Arc::clone(&job));
        }
        let state = state.clone();
        tokio::spawn(async move {
            tracing::info!("Auto-tune started for '{}'", model.id);
            run(&job, &state, &model, base).await;
            if let Some(s) = job.snapshot() {
                tracing::info!(
                    "Auto-tune for '{}' finished: {:?}, {} trials",
                    model.id,
                    s.phase,
                    s.trials.len()
                );
            }
        });
        Ok(status)
    }

    pub fn stop(&self) {
        if let Some(job) = self.job.lock().ok().and_then(|j| j.clone()) {
            job.cancelled.store(true, Ordering::SeqCst);
            job.cancel.notify_waiters();
        }
    }

    /// The preset of a finished trial, for saving.
    pub fn trial_preset(&self, index: usize) -> Result<(String, LoadPreset), TuneError> {
        let status = self.status().ok_or(TuneError::NoSuchTrial)?;
        status
            .trials
            .get(index)
            .filter(|t| t.prefill_tps.is_some() && t.decode_tps.is_some())
            .map(|t| (status.model_id.clone(), t.preset.clone()))
            .ok_or(TuneError::NoSuchTrial)
    }
}

/// Trials a run is expected to take before later stages are known.
fn planned_trials(is_moe: bool, base: &LoadPreset) -> usize {
    let batches = micro_batches(is_moe)
        .iter()
        .filter(|ub| **ub != base.ubatch_size)
        .count();
    let moe_extra = if is_moe {
        EXPERT_LAYER_STEPS.len() + 1
    } else {
        0
    };
    1 + batches + moe_extra
}

fn micro_batches(is_moe: bool) -> &'static [u32] {
    if is_moe {
        &MOE_MICRO_BATCHES
    } else {
        &DENSE_MICRO_BATCHES
    }
}

/// Any request running or waiting other than `own` leases of the tuner.
fn server_busy(state: &ServerState, own: usize) -> bool {
    let snap = state.scheduler.snapshot();
    let running: usize = snap.models.iter().map(|m| m.in_flight).sum();
    running > own || !snap.queue.is_empty()
}

fn with_micro_batch(base: &LoadPreset, ubatch: u32) -> LoadPreset {
    LoadPreset {
        ubatch_size: ubatch,
        batch_size: base.batch_size.max(ubatch),
        ..base.clone()
    }
}

async fn run(job: &Arc<Job>, state: &ServerState, model: &LocalModel, base: LoadPreset) {
    let was_loaded = state.runtime.get_slot(&model.id).await.is_some();
    let is_moe = model.metadata.as_ref().is_some_and(GgufMetadata::is_moe);
    let block_count = model
        .metadata
        .as_ref()
        .and_then(|m| m.block_count)
        .unwrap_or(0);

    let finished = 'search: {
        // Baseline: the preset as saved.
        let Some(stop) = trial(job, state, model, base.clone(), true).await else {
            break 'search None;
        };
        if let Some(stop) = stop {
            break 'search Some(stop);
        }

        // Stage 1: micro-batch size.
        for &ub in micro_batches(is_moe) {
            if ub == base.ubatch_size {
                continue;
            }
            if let Some(Some(stop)) =
                trial(job, state, model, with_micro_batch(&base, ub), false).await
            {
                break 'search Some(stop);
            }
        }
        let Some(best) = best_trial(job) else {
            break 'search None;
        };

        // Stage 2: expert layers in system RAM, around what the best trial used.
        if let Some(MoeOffloadAction::FirstNLayers(n)) = best.moe_action {
            for step in EXPERT_LAYER_STEPS {
                let layers = i64::from(n) + step;
                if layers < 1 || layers > i64::from(block_count) {
                    job.update(|s| s.planned = s.planned.saturating_sub(1));
                    continue;
                }
                let preset = LoadPreset {
                    moe_offload: MoeOffloadMode::FirstNLayers,
                    moe_cpu_layers: u32::try_from(layers).ok(),
                    ..best.preset.clone()
                };
                if let Some(Some(stop)) = trial(job, state, model, preset, false).await {
                    break 'search Some(stop);
                }
            }
        } else if is_moe {
            job.update(|s| s.planned = s.planned.saturating_sub(EXPERT_LAYER_STEPS.len()));
        }

        // Stage 3: expert cache on or off, for the best setting with experts in RAM.
        match best_trial(job).and_then(|best| cache_variant(&best)) {
            Some(preset) => {
                if let Some(Some(stop)) = trial(job, state, model, preset, false).await {
                    break 'search Some(stop);
                }
            }
            None if is_moe => job.update(|s| s.planned = s.planned.saturating_sub(1)),
            None => {}
        }

        // Stage 3b: hot-expert pinning, when the active llama-server binary supports it.
        let supports_pin = {
            let cfg = state.config.read().await;
            let hw = state.hardware.read().await;
            enif_runtime::discover_runtime(&cfg, &hw).is_some_and(|rt| rt.capabilities.moe_pin)
        };
        if supports_pin && let Some(preset) = best_trial(job).and_then(|best| pin_variant(&best)) {
            job.update(|s| s.planned += 1);
            if let Some(Some(stop)) = trial(job, state, model, preset, false).await {
                break 'search Some(stop);
            }
        }
        None
    };

    job.update(|s| {
        if let Some(stop) = finished {
            s.phase = TunePhase::Stopped;
            s.stop_reason = Some(stop);
        } else if s.trials.iter().any(|t| t.prefill_tps.is_some()) {
            s.phase = TunePhase::Done;
        } else {
            s.phase = TunePhase::Failed;
            s.error = s.trials.iter().find_map(|t| t.error.clone());
        }
        for t in &mut s.trials {
            t.running = false;
        }
        s.planned = s.trials.len();
        s.finished_at = Some(Utc::now());
        rank(s);
    });
    restore(state, model, was_loaded).await;
}

/// The preset with the expert placement a trial actually used, so a variant of it keeps it.
fn pin_moe_plan(preset: &LoadPreset, action: Option<MoeOffloadAction>) -> LoadPreset {
    let mut out = preset.clone();
    match action {
        Some(MoeOffloadAction::AllCpu) => out.moe_offload = MoeOffloadMode::AllCpu,
        Some(MoeOffloadAction::FirstNLayers(n)) => {
            out.moe_offload = MoeOffloadMode::FirstNLayers;
            out.moe_cpu_layers = Some(n);
        }
        _ => {}
    }
    out
}

/// The best trial's settings with the expert cache switched: off when it used one, otherwise a
/// cache of a tenth of the experts in RAM. `None` when the trial kept no experts in RAM.
fn cache_variant(best: &TuneTrial) -> Option<LoadPreset> {
    if !best.moe_action.is_some_and(MoeOffloadAction::is_offloading) {
        return None;
    }
    let cache = match best.moe_cache_mib {
        Some(mib) if mib > 0 => 0,
        _ => {
            let host = best.host_expert_mib?;
            let mib = (host * TRY_CACHE_PERCENT / 100).max(MIN_TRY_CACHE_MIB);
            u32::try_from(mib).unwrap_or(u32::MAX)
        }
    };
    let mut preset = pin_moe_plan(&best.preset, best.moe_action);
    preset.moe_cache_mib = Some(cache);
    Some(preset)
}

/// The best trial's settings with hot-expert pinning switched: off when it pinned experts,
/// otherwise pure pinning sized at a tenth of the experts in RAM (at least 512 MiB).
fn pin_variant(best: &TuneTrial) -> Option<LoadPreset> {
    if !best.moe_action.is_some_and(MoeOffloadAction::is_offloading) {
        return None;
    }
    let mut preset = pin_moe_plan(&best.preset, best.moe_action);
    match best.moe_pin_mib {
        Some(mib) if mib > 0 => {
            preset.moe_pin_mib = Some(0);
        }
        _ => {
            let host = best.host_expert_mib?;
            let mib = (host * TRY_CACHE_PERCENT / 100).max(MIN_TRY_CACHE_MIB);
            preset.moe_cache_mib = Some(0);
            preset.moe_pin_mib = Some(u32::try_from(mib).unwrap_or(u32::MAX));
        }
    }
    Some(preset)
}

/// The best balanced trial so far.
fn best_trial(job: &Job) -> Option<TuneTrial> {
    let mut s = job.snapshot()?;
    rank(&mut s);
    s.best_balanced.and_then(|i| s.trials.get(i).cloned())
}

/// Picks the best trials: balanced (geometric mean of both speeds relative to the reference),
/// fastest replies and fastest prompt processing.
fn rank(s: &mut TuneStatus) {
    let ok: Vec<(usize, f64, f64)> = s
        .trials
        .iter()
        .enumerate()
        .filter_map(|(i, t)| Some((i, t.prefill_tps?, t.decode_tps?)))
        .filter(|(_, pp, tg)| *pp > 0.0 && *tg > 0.0)
        .collect();
    let reference = s
        .trials
        .iter()
        .position(|t| t.baseline)
        .and_then(|i| ok.iter().find(|(j, ..)| *j == i))
        .or_else(|| ok.first())
        .copied();
    let Some((_, pp0, tg0)) = reference else {
        s.best_balanced = None;
        s.best_replies = None;
        s.best_long_prompts = None;
        return;
    };
    let pick = |score: &dyn Fn(f64, f64) -> f64| {
        ok.iter()
            .max_by(|a, b| score(a.1, a.2).total_cmp(&score(b.1, b.2)))
            .map(|(i, ..)| *i)
    };
    s.best_balanced = pick(&|pp, tg| ((pp / pp0) * (tg / tg0)).sqrt());
    s.best_replies = pick(&|_, tg| tg);
    s.best_long_prompts = pick(&|pp, _| pp);
}

/// Runs one trial and records it. `None` = the job is gone; `Some(Some(stop))` = stop the run.
async fn trial(
    job: &Arc<Job>,
    state: &ServerState,
    model: &LocalModel,
    preset: LoadPreset,
    baseline: bool,
) -> Option<Option<TuneStop>> {
    let index = {
        let mut s = job.status.lock().ok()?;
        s.trials.push(TuneTrial {
            preset: preset.clone(),
            baseline,
            running: true,
            moe_action: None,
            moe_cache_mib: None,
            moe_pin_mib: None,
            prefill_tps: None,
            decode_tps: None,
            prompt_tokens: None,
            error: None,
            host_expert_mib: None,
        });
        s.planned = s.planned.max(s.trials.len());
        s.trials.len() - 1
    };
    let outcome = tokio::select! {
        outcome = measure(job, state, model, &preset) => outcome,
        () = job.cancel.notified() => TrialOutcome::Stop(TuneStop::Cancelled),
    };
    let outcome = if job.is_cancelled() {
        TrialOutcome::Stop(TuneStop::Cancelled)
    } else {
        outcome
    };
    let stop = match outcome {
        TrialOutcome::Measured(m) => {
            job.update(|s| {
                if let Some(t) = s.trials.get_mut(index) {
                    t.moe_action = m.moe_action;
                    t.moe_cache_mib = m.moe_cache_mib;
                    t.moe_pin_mib = m.moe_pin_mib;
                    t.prefill_tps = Some(m.prefill_tps);
                    t.decode_tps = Some(m.decode_tps);
                    t.prompt_tokens = m.prompt_tokens;
                    t.host_expert_mib = m.host_expert_mib;
                }
                rank(s);
            });
            None
        }
        TrialOutcome::Failed(error) => {
            tracing::info!("Auto-tune trial failed for '{}': {error}", model.id);
            job.update(|s| {
                if let Some(t) = s.trials.get_mut(index) {
                    t.error = Some(error.chars().take(MAX_ERROR_CHARS).collect());
                }
            });
            None
        }
        TrialOutcome::Stop(stop) => {
            job.update(|s| {
                s.trials.truncate(index);
            });
            Some(stop)
        }
    };
    job.update(|s| {
        if let Some(t) = s.trials.get_mut(index) {
            t.running = false;
        }
    });
    Some(stop)
}

/// Loads `model` with `preset` and measures prompt processing and reply speed.
async fn measure(
    job: &Job,
    state: &ServerState,
    model: &LocalModel,
    preset: &LoadPreset,
) -> TrialOutcome {
    if state.runtime.get_slot(&model.id).await.is_some()
        && let Err(err) = state.scheduler.unload(&model.id).await
    {
        return TrialOutcome::Failed(err.to_string());
    }
    if job.is_cancelled() {
        return TrialOutcome::Stop(TuneStop::Cancelled);
    }
    if server_busy(state, 0) {
        return TrialOutcome::Stop(TuneStop::OtherRequests);
    }
    let cfg = state.config.read().await.clone();
    let hw = state.hardware.read().await.clone();
    let slot = match state.scheduler.load(model, preset.clone(), &cfg, &hw).await {
        Ok(slot) => slot,
        Err(err) => return TrialOutcome::Failed(err.to_string()),
    };
    let Some(lease) = state.scheduler.try_acquire_loaded(&model.id) else {
        return TrialOutcome::Failed("The model was unloaded right after loading".into());
    };
    let base = lease.upstream_base_url().to_string();
    let prompt_tokens = (preset
        .context_length
        .saturating_sub(DECODE_TOKENS + CONTEXT_MARGIN_TOKENS)
        * PROMPT_CONTEXT_PERCENT
        / 100)
        .min(TARGET_PROMPT_TOKENS);
    if prompt_tokens < MIN_PROMPT_TOKENS {
        return TrialOutcome::Failed("The context is too short to measure".into());
    }
    let prompt = synthetic_prompt(prompt_tokens);

    if let Err(err) = complete(state, &base, "Hello", WARMUP_TOKENS).await {
        return TrialOutcome::Failed(err);
    }
    let mut best_pp: f64 = 0.0;
    let mut best_tg: f64 = 0.0;
    let mut measured_tokens = None;
    for _ in 0..RUNS_PER_TRIAL {
        if server_busy(state, 1) {
            return TrialOutcome::Stop(TuneStop::OtherRequests);
        }
        let timings = match complete(state, &base, &prompt, DECODE_TOKENS).await {
            Ok(t) => t,
            Err(err) => return TrialOutcome::Failed(err),
        };
        let pp = timings.get("prompt_per_second").and_then(Value::as_f64);
        let tg = timings.get("predicted_per_second").and_then(Value::as_f64);
        let (Some(pp), Some(tg)) = (pp, tg) else {
            return TrialOutcome::Failed("llama-server reported no timings".into());
        };
        best_pp = best_pp.max(pp);
        best_tg = best_tg.max(tg);
        measured_tokens = timings.get("prompt_n").and_then(Value::as_u64);
    }
    if server_busy(state, 1) {
        return TrialOutcome::Stop(TuneStop::OtherRequests);
    }
    drop(lease);
    TrialOutcome::Measured(Measured {
        moe_action: slot
            .moe_plan
            .as_ref()
            .filter(|p| p.is_moe)
            .map(|p| p.action),
        moe_cache_mib: slot
            .moe_plan
            .as_ref()
            .filter(|p| p.action.is_offloading())
            .map(|p| p.cache_mib),
        moe_pin_mib: slot
            .moe_plan
            .as_ref()
            .filter(|p| p.action.is_offloading())
            .map(|p| p.pin_mib),
        prefill_tps: best_pp,
        decode_tps: best_tg,
        prompt_tokens: measured_tokens,
        host_expert_mib: slot
            .moe_plan
            .as_ref()
            .filter(|p| p.action.is_offloading())
            .map(|p| p.host_expert_bytes / BYTES_PER_MIB),
    })
}

/// One completion without prompt caching; returns llama-server's `timings`.
async fn complete(
    state: &ServerState,
    base: &str,
    prompt: &str,
    tokens: u32,
) -> Result<Value, String> {
    let body = json!({
        "prompt": prompt,
        "n_predict": tokens,
        "cache_prompt": false,
        "ignore_eos": true,
        "temperature": 0.0,
    });
    let response = state
        .http
        .post(format!("{base}/completion"))
        .timeout(REQUEST_TIMEOUT)
        .json(&body)
        .send()
        .await
        .map_err(|e| crate::cluster::describe_send_error(&e))?;
    let status = response.status();
    let value: Value = response.json().await.map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(crate::translate::error_message(
            value.to_string().as_bytes(),
        ));
    }
    value
        .get("timings")
        .cloned()
        .ok_or_else(|| "llama-server reported no timings".to_string())
}

/// About `tokens` tokens of varied words (the content does not matter, only the length).
fn synthetic_prompt(tokens: u32) -> String {
    let words = tokens * WORDS_PER_TEN_TOKENS / 10;
    let mut seed: u64 = u64::from(tokens);
    let mut out = String::with_capacity(words as usize * 8);
    for i in 0..words {
        seed = seed.wrapping_mul(LCG_MUL).wrapping_add(LCG_INC);
        let word = PROMPT_WORDS[(seed >> LCG_SHIFT) as usize % PROMPT_WORDS.len()];
        if i > 0 {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// Puts the model back: reloaded with its saved preset if it was loaded before, else unloaded.
async fn restore(state: &ServerState, model: &LocalModel, was_loaded: bool) {
    if state.runtime.get_slot(&model.id).await.is_some() {
        let _ = state.scheduler.unload(&model.id).await;
    }
    if was_loaded && let Err(err) = state.load_model(&model.id, None).await {
        tracing::warn!("Auto-tune could not reload '{}': {err}", model.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trial_with(pp: Option<f64>, tg: Option<f64>, baseline: bool) -> TuneTrial {
        TuneTrial {
            preset: LoadPreset::default(),
            baseline,
            running: false,
            moe_action: None,
            moe_cache_mib: None,
            moe_pin_mib: None,
            prefill_tps: pp,
            decode_tps: tg,
            prompt_tokens: None,
            error: None,
            host_expert_mib: None,
        }
    }

    fn status(trials: Vec<TuneTrial>) -> TuneStatus {
        TuneStatus {
            model_id: "m".into(),
            phase: TunePhase::Done,
            stop_reason: None,
            error: None,
            started_at: Utc::now(),
            finished_at: None,
            planned: trials.len(),
            trials,
            best_balanced: None,
            best_replies: None,
            best_long_prompts: None,
        }
    }

    #[test]
    fn ranks_balanced_against_the_baseline() {
        let mut s = status(vec![
            trial_with(Some(1000.0), Some(20.0), true),
            // Much faster prompts, slightly slower replies: best for long prompts and overall.
            trial_with(Some(2000.0), Some(18.0), false),
            // Fastest replies, slow prompts.
            trial_with(Some(600.0), Some(24.0), false),
            trial_with(None, None, false),
        ]);
        rank(&mut s);
        assert_eq!(s.best_long_prompts, Some(1));
        assert_eq!(s.best_replies, Some(2));
        assert_eq!(s.best_balanced, Some(1));
    }

    #[test]
    fn failed_baseline_uses_the_first_working_trial_as_reference() {
        let mut s = status(vec![
            trial_with(None, None, true),
            trial_with(Some(500.0), Some(10.0), false),
            trial_with(Some(400.0), Some(14.0), false),
        ]);
        rank(&mut s);
        assert_eq!(s.best_balanced, Some(2));
        let mut none = status(vec![trial_with(None, None, true)]);
        rank(&mut none);
        assert_eq!(none.best_balanced, None);
    }

    #[test]
    fn synthetic_prompt_has_roughly_the_requested_length() {
        let p = synthetic_prompt(1000);
        let words = p.split(' ').count();
        assert_eq!(words, 1000);
        assert_eq!(p, synthetic_prompt(1000), "deterministic");
    }

    #[test]
    fn plans_extra_stages_only_for_moe_models() {
        let base = LoadPreset::default();
        assert_eq!(planned_trials(false, &base), 3);
        assert_eq!(
            planned_trials(true, &base),
            1 + 2 + EXPERT_LAYER_STEPS.len() + 1
        );
    }

    #[test]
    fn pinning_keeps_the_placement_a_trial_used() {
        let p = pin_moe_plan(
            &LoadPreset::default(),
            Some(MoeOffloadAction::FirstNLayers(7)),
        );
        assert_eq!(p.moe_offload, MoeOffloadMode::FirstNLayers);
        assert_eq!(p.moe_cpu_layers, Some(7));
    }

    #[test]
    fn cache_step_tries_a_real_cache_or_turns_it_off() {
        let mut best = trial_with(Some(100.0), Some(10.0), true);
        assert!(
            cache_variant(&best).is_none(),
            "nothing in RAM, nothing to cache"
        );

        best.moe_action = Some(MoeOffloadAction::FirstNLayers(12));
        best.moe_cache_mib = Some(0);
        best.host_expert_mib = Some(20_000);
        let on = cache_variant(&best).expect("cache variant");
        assert_eq!(
            on.moe_cache_mib,
            Some(2_000),
            "a tenth of the experts in RAM"
        );
        assert_eq!(on.moe_cpu_layers, Some(12), "placement pinned");

        best.host_expert_mib = Some(1_000);
        assert_eq!(
            cache_variant(&best).and_then(|p| p.moe_cache_mib),
            Some(512)
        );

        best.moe_cache_mib = Some(4_096);
        assert_eq!(cache_variant(&best).and_then(|p| p.moe_cache_mib), Some(0));

        best.host_expert_mib = Some(30_000);
        best.moe_pin_mib = Some(0);
        let pin_on = pin_variant(&best).expect("pin variant");
        assert_eq!(pin_on.moe_cache_mib, Some(0));
        assert_eq!(
            pin_on.moe_pin_mib,
            Some((30_000 * TRY_CACHE_PERCENT / 100) as u32)
        );
        best.moe_pin_mib = Some(4_096);
        assert_eq!(pin_variant(&best).and_then(|p| p.moe_pin_mib), Some(0));
    }

    #[tokio::test]
    async fn tuner_rejects_mlx_models_explicitly() {
        let dir = std::env::temp_dir().join(format!("enif-tuner-mlx-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = enif_core::AppConfig {
            models_dir: dir.join("models"),
            ..Default::default()
        };
        cfg.server.port = 0;
        let auth = Arc::new(crate::auth::AuthService::open(dir.join("auth.json")).unwrap());
        let controller = crate::Controller::new(
            cfg,
            auth,
            crate::ControllerOptions {
                persist_config: false,
            },
        );
        let mlx_model = LocalModel {
            id: "mlx-community/Qwen3-4B-4bit".into(),
            display_name: "Qwen3-4B-4bit".into(),
            path: dir.join("models/Qwen3-4B-4bit"),
            shard_paths: vec![dir.join("models/Qwen3-4B-4bit/model.safetensors")],
            total_bytes: 2 * 1024 * 1024 * 1024,
            modified_at: None,
            quant: Some("MLX-4bit".into()),
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: Some("mlx-community/Qwen3-4B-4bit".into()),
            engine: enif_core::ModelEngine::Mlx,
            sd_components: None,
            onnx: None,
        };
        controller.state().models.write().await.push(mlx_model);

        let err = controller
            .tuner()
            .start(controller.state(), "mlx-community/Qwen3-4B-4bit")
            .await
            .unwrap_err();
        assert!(matches!(err, TuneError::UnsupportedEngine(_)));
        assert!(err.to_string().contains("llama.cpp"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
