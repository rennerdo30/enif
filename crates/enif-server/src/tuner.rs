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
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use enif_core::{
    GgufMetadata, KvCacheQuant, LoadPreset, LocalModel, ModelEngine, MoeDirectIoMode,
    MoeOffloadAction, MoeOffloadMode, SpeculativeMode,
};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Notify;

use crate::gateway::ServerState;

/// Micro-batch sizes tried for MoE models: large batches pay off when experts stream from RAM.
const MOE_MICRO_BATCHES: [u32; 3] = [512, 2048, 4096];
/// Micro-batch sizes tried for dense models.
const DENSE_MICRO_BATCHES: [u32; 3] = [512, 1024, 2048];
/// Number of MoE layer steps initially budgeted in `planned`.
const INITIAL_MOE_LAYER_BUDGET: usize = 3;
/// MLX KV cache bit widths tried on Apple Silicon (`None` = unquantized f16/bf16).
const MLX_KV_CANDIDATES: [Option<u8>; 3] = [None, Some(8), Some(4)];
/// Context threshold at which Q8_0 KV cache quantization is tried automatically.
const KV_QUANT_CONTEXT_THRESHOLD: u32 = 16_384;
/// Minimum host-resident MoE expert size (MiB) worth probing ForceOn Direct I/O when Auto is mmap.
const MIN_DIRECT_IO_PROBE_MIB: u64 = 4096;
/// Direct I/O auto threshold multiplier relative to available RAM (matches llama.cpp heuristic).
const DIRECT_IO_RAM_RATIO: f64 = 1.2;
/// Prompt length used to measure prompt processing (long enough for large micro-batches).
const TARGET_PROMPT_TOKENS: u32 = 4096;
const MIN_PROMPT_TOKENS: u32 = 256;
/// Tokens generated to measure reply speed.
const DECODE_TOKENS: u32 = 128;
/// Fewest reply tokens that still give a usable reply speed (MLX models may stop early).
const MIN_DECODE_TOKENS: u64 = 64;
/// Bias added to the stop tokens of MLX models so they never win while measuring.
const MLX_SUPPRESS_BIAS: f64 = -100.0;
/// How much faster than the saved preset an MLX setting must be to get a mark: repeated
/// measurements of the same setting differ by a few percent.
const MLX_MIN_GAIN: f64 = 1.05;
/// Ends the prompt for MLX models, so that they have something long to say.
const LONG_REPLY_INSTRUCTION: &str = "\n\nRepeat all of the words above in the same order.";
/// Requests a trial admits itself: one while loading and one that it holds while measuring.
const REQUESTS_PER_TRIAL: u64 = 2;
/// How long requests of others may keep running before auto-tune leaves the model as it is.
const MAX_DRAIN_PATIENCE: Duration = Duration::from_secs(120);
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
    #[serde(default)]
    pub engine: ModelEngine,
    pub phase: TunePhase,
    pub stop_reason: Option<TuneStop>,
    pub error: Option<String>,
    /// Why the model could not be put back after the run.
    #[serde(default)]
    pub restore_error: Option<String>,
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
        let base = state.config.read().await.preset_for(&model.id);
        validate_model(&model, &base)?;
        let status = TuneStatus {
            model_id: model.id.clone(),
            engine: model.engine,
            phase: TunePhase::Running,
            stop_reason: None,
            error: None,
            restore_error: None,
            started_at: Utc::now(),
            finished_at: None,
            planned: planned_trials_for(&model, &base),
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

/// Rejects non-chat engines/models and MLX on non-Apple-Silicon hosts.
fn validate_model(model: &LocalModel, preset: &LoadPreset) -> Result<(), TuneError> {
    match model.engine {
        ModelEngine::WhisperCpp => Err(TuneError::UnsupportedEngine(
            "Auto-tuning applies to chat LLMs only; Whisper speech-to-text models are not supported.".to_string(),
        )),
        ModelEngine::StableDiffusionCpp => Err(TuneError::UnsupportedEngine(
            "Auto-tuning applies to chat LLMs only; image generation models are not supported.".to_string(),
        )),
        ModelEngine::Onnx => Err(TuneError::UnsupportedEngine(
            "Auto-tuning applies to chat LLMs only; ONNX speech models are not supported.".to_string(),
        )),
        // Their server quantizes the KV cache from token 5000 on, more than a trial measures.
        ModelEngine::Mlx if model.supports_vision() => Err(TuneError::UnsupportedEngine(
            "Auto-tune compares KV cache settings for MLX models. They have no effect on vision models at the prompt lengths it measures.".to_string(),
        )),
        ModelEngine::Mlx => {
            if enif_runtime::is_mlx_supported() {
                Ok(())
            } else {
                Err(TuneError::UnsupportedEngine(
                    "MLX auto-tuning requires an Apple Silicon macOS host.".to_string(),
                ))
            }
        }
        ModelEngine::LlamaCpp => {
            if model.is_embedding() || preset.embeddings {
                return Err(TuneError::UnsupportedEngine(
                    "Auto-tuning applies to chat LLMs only; embedding models are not supported.".to_string(),
                ));
            }
            if model.is_rerank() || preset.reranking {
                return Err(TuneError::UnsupportedEngine(
                    "Auto-tuning applies to chat LLMs only; reranking models are not supported.".to_string(),
                ));
            }
            if model.is_speech() {
                return Err(TuneError::UnsupportedEngine(
                    "Auto-tuning applies to chat LLMs only; speech generation models are not supported.".to_string(),
                ));
            }
            Ok(())
        }
    }
}

/// Unique MLX KV cache quantization candidates starting after the baseline value.
fn mlx_kv_variants(baseline: Option<u8>) -> Vec<Option<u8>> {
    MLX_KV_CANDIDATES
        .into_iter()
        .filter(|&bits| bits != baseline)
        .collect()
}

/// Trials a run is expected to take for `model` before later stages are known.
fn planned_trials_for(model: &LocalModel, base: &LoadPreset) -> usize {
    if model.engine == ModelEngine::Mlx {
        return 1 + mlx_kv_variants(base.mlx_kv_bits).len();
    }
    let is_moe = model.metadata.as_ref().is_some_and(GgufMetadata::is_moe);
    planned_trials(is_moe, base)
}

/// Trials a llama.cpp run is expected to take before later stages are known.
fn planned_trials(is_moe: bool, base: &LoadPreset) -> usize {
    let batches = micro_batches(is_moe)
        .iter()
        .filter(|ub| **ub != base.ubatch_size)
        .count();
    let moe_extra = if is_moe {
        INITIAL_MOE_LAYER_BUDGET + 1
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

        if model.engine == ModelEngine::Mlx {
            for kv_bits in mlx_kv_variants(base.mlx_kv_bits) {
                let preset = LoadPreset {
                    mlx_kv_bits: kv_bits,
                    ..base.clone()
                };
                if let Some(Some(stop)) = trial(job, state, model, preset, false).await {
                    break 'search Some(stop);
                }
            }
            break 'search None;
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

        // Stage 1b: Flash Attention and KV cache quantization.
        if !best.preset.flash_attention {
            job.update(|s| s.planned += 1);
            let preset = LoadPreset {
                flash_attention: true,
                ..best.preset.clone()
            };
            if let Some(Some(stop)) = trial(job, state, model, preset, false).await {
                break 'search Some(stop);
            }
        }
        if let Some(best) = best_trial(job)
            && should_try_kv_quant(&best.preset, is_moe)
        {
            job.update(|s| s.planned += 1);
            let preset = LoadPreset {
                flash_attention: true,
                kv_cache_k: KvCacheQuant::Q8_0,
                kv_cache_v: KvCacheQuant::Q8_0,
                ..best.preset.clone()
            };
            if let Some(Some(stop)) = trial(job, state, model, preset, false).await {
                break 'search Some(stop);
            }
        }
        let Some(best) = best_trial(job) else {
            break 'search None;
        };

        // Stage 2: expert layers in system RAM, scaled with model depth (including AllCpu).
        let layer_candidates = moe_layer_candidates(best.moe_action, block_count);
        if is_moe {
            job.update(|s| {
                s.planned =
                    (s.planned + layer_candidates.len()).saturating_sub(INITIAL_MOE_LAYER_BUDGET);
            });
        }
        for layers in layer_candidates {
            let preset = LoadPreset {
                moe_offload: MoeOffloadMode::FirstNLayers,
                moe_cpu_layers: Some(layers),
                ..best.preset.clone()
            };
            if let Some(Some(stop)) = trial(job, state, model, preset, false).await {
                break 'search Some(stop);
            }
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
        let (supports_pin, ram_available_bytes) = {
            let cfg = state.config.read().await;
            let hw = state.hardware.read().await;
            let pin =
                enif_runtime::discover_runtime(&cfg, &hw).is_some_and(|rt| rt.capabilities.moe_pin);
            (pin, hw.ram_available_bytes)
        };
        if supports_pin && let Some(preset) = best_trial(job).and_then(|best| pin_variant(&best)) {
            job.update(|s| s.planned += 1);
            if let Some(Some(stop)) = trial(job, state, model, preset, false).await {
                break 'search Some(stop);
            }
        }

        // Stage 3c: MoE Direct I/O toggle when offloading with active GPU cache or pin.
        if let Some(preset) =
            best_trial(job).and_then(|best| direct_io_variant(&best, ram_available_bytes))
        {
            job.update(|s| s.planned += 1);
            if let Some(Some(stop)) = trial(job, state, model, preset, false).await {
                break 'search Some(stop);
            }
        }

        // Stage 4: MTP speculative decoding toggle when supported and not AllCpu.
        if let Some(preset) = best_trial(job).and_then(|best| mtp_variant(model, &best)) {
            job.update(|s| s.planned += 1);
            if let Some(Some(stop)) = trial(job, state, model, preset, false).await {
                break 'search Some(stop);
            }
        }
        None
    };

    // The run only counts as finished once the model is back, so no new run starts too early.
    let restored = restore(state, model, was_loaded).await;
    if let Err(err) = &restored {
        tracing::warn!("Auto-tune could not put the model back: {err}");
    }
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
        s.restore_error = restored.err();
        for t in &mut s.trials {
            t.running = false;
        }
        s.planned = s.trials.len();
        s.finished_at = Some(Utc::now());
        rank(s);
    });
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

/// Whether Q8_0 KV cache quantization is worth probing from an F16/F16 baseline.
fn should_try_kv_quant(preset: &LoadPreset, is_moe: bool) -> bool {
    preset.kv_cache_k == KvCacheQuant::F16
        && preset.kv_cache_v == KvCacheQuant::F16
        && (preset.context_length >= KV_QUANT_CONTEXT_THRESHOLD
            || is_moe
            || preset.gpu_layers.is_some())
}

/// Candidate `FirstNLayers` expert offload counts scaled to `block_count`, including stepping down
/// from `AllCpu` on models with at least 4 layers.
fn moe_layer_candidates(action: Option<MoeOffloadAction>, block_count: u32) -> Vec<u32> {
    if block_count == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    match action {
        Some(MoeOffloadAction::FirstNLayers(n)) => {
            let step_small = (i64::from(block_count) / 16).max(2);
            let step_large = (i64::from(block_count) / 8).max(4);
            for delta in [-step_small, step_small, step_large] {
                let raw = i64::from(n) + delta;
                if raw < 1 || raw > i64::from(block_count) {
                    continue;
                }
                let val = raw as u32;
                if val != n && !out.contains(&val) {
                    out.push(val);
                }
            }
        }
        Some(MoeOffloadAction::AllCpu) if block_count >= 4 => {
            for target in [(block_count * 3 / 4).max(1), (block_count / 2).max(1)] {
                if target < block_count && !out.contains(&target) {
                    out.push(target);
                }
            }
        }
        _ => {}
    }
    out
}

/// Toggles MoE Direct I/O when offloading with an active GPU cache or hot-expert pin.
fn direct_io_variant(best: &TuneTrial, ram_available_bytes: u64) -> Option<LoadPreset> {
    if !best.moe_action.is_some_and(MoeOffloadAction::is_offloading) {
        return None;
    }
    let has_active_gpu_cache =
        best.moe_cache_mib.unwrap_or(0) > 0 || best.moe_pin_mib.unwrap_or(0) > 0;
    if !has_active_gpu_cache {
        return None;
    }
    let next_mode = match best.preset.moe_direct_io {
        MoeDirectIoMode::ForceOn => MoeDirectIoMode::ForceOff,
        MoeDirectIoMode::ForceOff => MoeDirectIoMode::ForceOn,
        MoeDirectIoMode::Auto => {
            let host_mib = best.host_expert_mib.unwrap_or(0);
            let host_bytes = host_mib.saturating_mul(BYTES_PER_MIB);
            if (host_bytes as f64) > (ram_available_bytes as f64) * DIRECT_IO_RAM_RATIO {
                MoeDirectIoMode::ForceOff
            } else if host_mib >= MIN_DIRECT_IO_PROBE_MIB {
                MoeDirectIoMode::ForceOn
            } else {
                return None;
            }
        }
    };
    let mut preset = pin_moe_plan(&best.preset, best.moe_action);
    if preset.moe_cache_mib.is_none()
        && let Some(mib) = best.moe_cache_mib
    {
        preset.moe_cache_mib = Some(mib);
    }
    if preset.moe_pin_mib.is_none()
        && let Some(mib) = best.moe_pin_mib.filter(|&m| m > 0)
    {
        preset.moe_pin_mib = Some(mib);
    }
    preset.moe_direct_io = next_mode;
    Some(preset)
}

/// Whether the model has either a sibling draft GGUF or embedded MTP heads.
fn has_mtp_support(model: &LocalModel) -> bool {
    model.draft_path.is_some()
        || model
            .metadata
            .as_ref()
            .and_then(|m| m.nextn_predict_layers)
            .is_some_and(|n| n > 0)
}

/// Toggles MTP speculative decoding when supported and experts are not all in RAM (`AllCpu`).
fn mtp_variant(model: &LocalModel, best: &TuneTrial) -> Option<LoadPreset> {
    if !has_mtp_support(model) || best.moe_action == Some(MoeOffloadAction::AllCpu) {
        return None;
    }
    let mut preset = pin_moe_plan(&best.preset, best.moe_action);
    preset.speculative = match preset.speculative {
        SpeculativeMode::Off => SpeculativeMode::Mtp,
        SpeculativeMode::Mtp => SpeculativeMode::Off,
    };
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
/// fastest replies and fastest prompt processing. The reference keeps a mark unless another
/// trial is faster by more than the engine's measurement noise.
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
    let Some((reference_index, pp0, tg0)) = reference else {
        s.best_balanced = None;
        s.best_replies = None;
        s.best_long_prompts = None;
        return;
    };
    let min_gain = if s.engine == ModelEngine::Mlx {
        MLX_MIN_GAIN
    } else {
        1.0
    };
    let pick = |score: &dyn Fn(f64, f64) -> f64| {
        ok.iter()
            .max_by(|a, b| score(a.1, a.2).total_cmp(&score(b.1, b.2)))
            .filter(|(_, pp, tg)| score(*pp, *tg) >= score(pp0, tg0) * min_gain)
            .map_or(Some(reference_index), |(i, ..)| Some(*i))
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
    let notified = job.cancel.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    if job.is_cancelled() {
        job.update(|s| {
            s.trials.truncate(index);
        });
        return Some(Some(TuneStop::Cancelled));
    }
    let outcome = tokio::select! {
        outcome = measure(job, state, model, &preset) => outcome,
        () = &mut notified => TrialOutcome::Stop(TuneStop::Cancelled),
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
    if server_busy(state, 0) {
        return TrialOutcome::Stop(TuneStop::OtherRequests);
    }
    if !unload_when_idle(state, model).await {
        return TrialOutcome::Stop(TuneStop::OtherRequests);
    }
    if job.is_cancelled() {
        return TrialOutcome::Stop(TuneStop::Cancelled);
    }
    if server_busy(state, 0) {
        return TrialOutcome::Stop(TuneStop::OtherRequests);
    }
    let own_requests = state.scheduler.admitted_requests() + REQUESTS_PER_TRIAL;
    // Also true after a request that already finished: it slowed the measurement down.
    let disturbed = || server_busy(state, 1) || state.scheduler.admitted_requests() != own_requests;
    // A failure while others use the server says nothing about the settings.
    let failed = |error: String| {
        if disturbed() {
            TrialOutcome::Stop(TuneStop::OtherRequests)
        } else {
            TrialOutcome::Failed(error)
        }
    };
    let cfg = state.config.read().await.clone();
    let hw = state.hardware.read().await.clone();
    let slot = match state.scheduler.load(model, preset.clone(), &cfg, &hw).await {
        Ok(slot) => slot,
        // Let a request that waits for this model have it instead of starting the next trial.
        Err(_) if server_busy(state, 0) => return TrialOutcome::Stop(TuneStop::OtherRequests),
        Err(err) => return TrialOutcome::Failed(err.to_string()),
    };
    let Some(lease) = state.scheduler.try_acquire_loaded(&model.id) else {
        return TrialOutcome::Failed("The model was unloaded right after loading".into());
    };
    if state.scheduler.requested_preset(&model.id).as_ref() != Some(preset) {
        // Another load of this model came first, so these are not the trial's settings.
        return TrialOutcome::Stop(TuneStop::OtherRequests);
    }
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

    let mut best_pp: f64 = 0.0;
    let mut best_tg: f64 = 0.0;
    let mut measured_tokens = None;

    if model.engine == ModelEngine::Mlx {
        let stop_tokens = mlx_stop_tokens(&model.path).await;
        if let Err(err) =
            complete_mlx_stream(state, &base, "Hello", WARMUP_TOKENS, &stop_tokens).await
        {
            return failed(err);
        }
        // The launcher tries the cache right after loading, before the first reply.
        if preset.mlx_kv_bits.is_some()
            && state
                .runtime
                .get_slot(&model.id)
                .await
                .is_some_and(|slot| kv_quant_unsupported(&slot.recent_logs))
        {
            return failed(format!(
                "{}. It runs without it.",
                enif_runtime::MLX_KV_QUANT_UNSUPPORTED
            ));
        }
        for run_idx in 0..RUNS_PER_TRIAL {
            if disturbed() {
                return TrialOutcome::Stop(TuneStop::OtherRequests);
            }
            // Vary the prompt seed per run so mlx_lm.server's LRU prompt cache does not skew run 2.
            let mut prompt = synthetic_prompt_with_seed(prompt_tokens, (run_idx as u64) + 1);
            prompt.push_str(LONG_REPLY_INSTRUCTION);
            let run = match complete_mlx_stream(state, &base, &prompt, DECODE_TOKENS, &stop_tokens)
                .await
            {
                Ok(run) => run,
                Err(err) => return failed(err),
            };
            if run.reply_tokens < MIN_DECODE_TOKENS {
                return failed(format!(
                    "The model stopped after {} of {DECODE_TOKENS} tokens, too few to measure reply speed",
                    run.reply_tokens
                ));
            }
            best_pp = best_pp.max(run.prefill_tps);
            best_tg = best_tg.max(run.decode_tps);
            measured_tokens = Some(run.prompt_tokens);
        }
        if disturbed() {
            return TrialOutcome::Stop(TuneStop::OtherRequests);
        }
        drop(lease);
        return TrialOutcome::Measured(Measured {
            moe_action: None,
            moe_cache_mib: None,
            moe_pin_mib: None,
            prefill_tps: best_pp,
            decode_tps: best_tg,
            prompt_tokens: measured_tokens,
            host_expert_mib: None,
        });
    }

    let prompt = synthetic_prompt(prompt_tokens);

    if let Err(err) = complete(state, &base, "Hello", WARMUP_TOKENS).await {
        return failed(err);
    }
    for _ in 0..RUNS_PER_TRIAL {
        if disturbed() {
            return TrialOutcome::Stop(TuneStop::OtherRequests);
        }
        let timings = match complete(state, &base, &prompt, DECODE_TOKENS).await {
            Ok(t) => t,
            Err(err) => return failed(err),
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
    if disturbed() {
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

/// Parsed signal from one SSE line emitted by `mlx_lm.server`.
#[derive(Debug, Default, PartialEq, Eq)]
struct MlxSseEvent {
    has_delta: bool,
    done: bool,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    error: Option<String>,
}

fn parse_mlx_sse_chunk(line: &str) -> MlxSseEvent {
    let trimmed = line.trim();
    let Some(data) = trimmed.strip_prefix("data:") else {
        return MlxSseEvent::default();
    };
    let data = data.trim();
    if data.is_empty() {
        return MlxSseEvent::default();
    }
    if data == "[DONE]" {
        return MlxSseEvent {
            done: true,
            ..Default::default()
        };
    }
    let Ok(value) = serde_json::from_str::<Value>(data) else {
        return MlxSseEvent::default();
    };
    if let Some(err) = value.get("error") {
        let msg = err
            .as_str()
            .map(ToString::to_string)
            .or_else(|| {
                err.get("message")
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
            })
            .unwrap_or_else(|| err.to_string());
        return MlxSseEvent {
            error: Some(msg),
            ..Default::default()
        };
    }
    let has_delta = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("delta"))
        .is_some_and(|d| {
            d.get("content")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
                || crate::translate::reasoning_text(d).is_some()
        });
    let usage = value.get("usage");
    MlxSseEvent {
        has_delta,
        done: false,
        prompt_tokens: usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(Value::as_u64),
        completion_tokens: usage
            .and_then(|u| u.get("completion_tokens"))
            .and_then(Value::as_u64),
        error: None,
    }
}

/// Token ids that end a reply of the MLX model in `dir`. `mlx_lm.server` has no `ignore_eos`, so
/// the measurement suppresses these to get replies of full length.
async fn mlx_stop_tokens(dir: &std::path::Path) -> Vec<u64> {
    let mut ids = Vec::new();
    for file in ["generation_config.json", "config.json"] {
        match read_json(&dir.join(file)).await["eos_token_id"] {
            Value::Array(ref list) => ids.extend(list.iter().filter_map(Value::as_u64)),
            ref id => ids.extend(id.as_u64()),
        }
    }
    if ids.is_empty() {
        // Like mlx-lm, fall back to the tokenizer's end-of-sequence token.
        let tokenizer = read_json(&dir.join("tokenizer_config.json")).await;
        let eos = &tokenizer["eos_token"];
        if let (Some(eos), Some(tokens)) = (
            eos.as_str().or_else(|| eos["content"].as_str()),
            tokenizer["added_tokens_decoder"].as_object(),
        ) {
            ids.extend(
                tokens
                    .iter()
                    .filter(|(_, token)| token["content"] == eos)
                    .filter_map(|(id, _)| id.parse::<u64>().ok()),
            );
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// The JSON file at `path`, or `null` when it is missing or invalid.
async fn read_json(path: &std::path::Path) -> Value {
    match tokio::fs::read(path).await {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_default(),
        Err(_) => Value::Null,
    }
}

/// Chat request that measures `tokens` reply tokens without letting the model stop early.
fn mlx_measure_body(prompt: &str, tokens: u32, stop_tokens: &[u64]) -> Value {
    let mut body = json!({
        "model": crate::forward::MLX_WIRE_MODEL,
        "messages": [{ "role": "user", "content": prompt }],
        "max_tokens": tokens,
        "temperature": 0.0,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if !stop_tokens.is_empty() {
        let bias: serde_json::Map<String, Value> = stop_tokens
            .iter()
            .map(|id| (id.to_string(), json!(MLX_SUPPRESS_BIAS)))
            .collect();
        body["logit_bias"] = Value::Object(bias);
    }
    body
}

/// Speeds of one measured request to `mlx_lm.server`.
struct MlxRun {
    prefill_tps: f64,
    decode_tps: f64,
    prompt_tokens: u64,
    reply_tokens: u64,
}

/// Streams one chat completion from `mlx_lm.server` and derives its speeds from the time to the
/// first token and the time until the end.
async fn complete_mlx_stream(
    state: &ServerState,
    base: &str,
    prompt: &str,
    tokens: u32,
    stop_tokens: &[u64],
) -> Result<MlxRun, String> {
    let body = mlx_measure_body(prompt, tokens, stop_tokens);
    let t_start = Instant::now();
    let response = state
        .http
        .post(format!("{base}/v1/chat/completions"))
        .timeout(REQUEST_TIMEOUT)
        .json(&body)
        .send()
        .await
        .map_err(|e| crate::cluster::describe_send_error(&e))?;
    let status = response.status();
    if !status.is_success() {
        let bytes = response.bytes().await.map_err(|e| e.to_string())?;
        return Err(crate::translate::error_message(&bytes));
    }

    let mut stream = response.bytes_stream();
    let mut pending = Vec::<u8>::new();
    let mut t_first: Option<Instant> = None;
    let mut delta_chunks: u64 = 0;
    let mut prompt_tokens: Option<u64> = None;
    let mut completion_tokens: Option<u64> = None;
    let mut done = false;

    while let Some(item) = stream.next().await {
        let chunk = item.map_err(|e| e.to_string())?;
        pending.extend_from_slice(&chunk);
        while let Some(pos) = pending.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = pending.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let ev = parse_mlx_sse_chunk(&line);
            if let Some(err) = ev.error {
                return Err(err);
            }
            if ev.has_delta {
                if t_first.is_none() {
                    t_first = Some(Instant::now());
                }
                delta_chunks += 1;
            }
            if ev.prompt_tokens.is_some() {
                prompt_tokens = ev.prompt_tokens;
            }
            if ev.completion_tokens.is_some() {
                completion_tokens = ev.completion_tokens;
            }
            if ev.done {
                done = true;
                break;
            }
        }
        if done {
            break;
        }
    }
    if !done && !pending.is_empty() {
        let line = String::from_utf8_lossy(&pending);
        let ev = parse_mlx_sse_chunk(&line);
        if let Some(err) = ev.error {
            return Err(err);
        }
        if ev.has_delta {
            if t_first.is_none() {
                t_first = Some(Instant::now());
            }
            delta_chunks += 1;
        }
        if ev.prompt_tokens.is_some() {
            prompt_tokens = ev.prompt_tokens;
        }
        if ev.completion_tokens.is_some() {
            completion_tokens = ev.completion_tokens;
        }
    }

    let t_end = Instant::now();
    let Some(t_first) = t_first else {
        return Err("mlx_lm.server returned no tokens".to_string());
    };
    // The prompts are one token per word, so the word count stands in for a missing count.
    let prompt_n = prompt_tokens.unwrap_or_else(|| prompt.split(' ').count() as u64);
    let completion_n = completion_tokens.unwrap_or(delta_chunks).max(1);
    let ttft_secs = t_first.duration_since(t_start).as_secs_f64().max(1e-4);
    let decode_secs = t_end.duration_since(t_first).as_secs_f64().max(1e-4);
    Ok(MlxRun {
        prefill_tps: (prompt_n as f64) / ttft_secs,
        decode_tps: ((completion_n.saturating_sub(1).max(1)) as f64) / decode_secs,
        prompt_tokens: prompt_n,
        reply_tokens: completion_n,
    })
}

/// About `tokens` tokens of varied words (the content does not matter, only the length).
fn synthetic_prompt(tokens: u32) -> String {
    synthetic_prompt_with_seed(tokens, 0)
}

/// Deterministic prompt generator with an optional `salt` so repeated MLX runs miss prompt cache.
fn synthetic_prompt_with_seed(tokens: u32, salt: u64) -> String {
    let words = tokens * WORDS_PER_TEN_TOKENS / 10;
    let mut seed: u64 = u64::from(tokens) ^ salt.wrapping_mul(LCG_MUL);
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

/// Whether the MLX launcher found that the loaded model cannot use a quantized KV cache.
fn kv_quant_unsupported(logs: &[String]) -> bool {
    logs.iter()
        .any(|line| line.contains(enif_runtime::MLX_KV_QUANT_UNSUPPORTED))
}

/// Unloads the model once others are done with it. `false` when they take too long: requests
/// waiting behind them must still get their turn before the queue timeout.
async fn unload_when_idle(state: &ServerState, model: &LocalModel) -> bool {
    let queue_timeout = Duration::from_secs(state.config.read().await.server.queue_timeout_secs);
    state
        .scheduler
        .unload_when_idle(&model.id, MAX_DRAIN_PATIENCE.min(queue_timeout / 2))
        .await
}

/// Puts the model back: loaded with its saved preset if it was loaded before, else unloaded.
/// Requests that are using it finish first. The error says why the model is not back.
async fn restore(state: &ServerState, model: &LocalModel, was_loaded: bool) -> Result<(), String> {
    let saved = state.config.read().await.preset_for(&model.id);
    let has_saved_preset = state.scheduler.requested_preset(&model.id).as_ref() == Some(&saved);
    // It may run with the saved preset already, for the baseline or for a waiting request.
    let keep = has_saved_preset && (was_loaded || state.scheduler.is_wanted(&model.id));
    if !keep && !unload_when_idle(state, model).await {
        return Err(format!(
            "'{}' is still answering another request. It keeps the settings of the last trial until it is loaded again.",
            model.display_name
        ));
    }
    if was_loaded {
        state
            .load_model(&model.id, None)
            .await
            .map_err(|err| format!("'{}' could not be loaded again: {err}", model.display_name))?;
    }
    Ok(())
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
            engine: ModelEngine::LlamaCpp,
            phase: TunePhase::Done,
            stop_reason: None,
            error: None,
            restore_error: None,
            started_at: Utc::now(),
            finished_at: None,
            planned: trials.len(),
            trials,
            best_balanced: None,
            best_replies: None,
            best_long_prompts: None,
        }
    }

    fn dummy_model(id: &str, engine: ModelEngine, dir: &std::path::Path) -> LocalModel {
        LocalModel {
            id: id.into(),
            display_name: id.into(),
            path: dir.join("model.bin"),
            shard_paths: vec![dir.join("model.bin")],
            total_bytes: 2 * 1024 * 1024 * 1024,
            modified_at: None,
            quant: Some("Q4_K_M".into()),
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: None,
            engine,
            sd_components: None,
            onnx: None,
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
        assert_ne!(
            synthetic_prompt_with_seed(1000, 1),
            synthetic_prompt_with_seed(1000, 2),
            "different seeds produce distinct prompts"
        );
    }

    #[test]
    fn plans_extra_stages_only_for_moe_models() {
        let base = LoadPreset::default();
        assert_eq!(planned_trials(false, &base), 3);
        assert_eq!(
            planned_trials(true, &base),
            1 + 2 + INITIAL_MOE_LAYER_BUDGET + 1
        );
        let mlx = dummy_model("mlx-m", ModelEngine::Mlx, std::path::Path::new("."));
        assert_eq!(planned_trials_for(&mlx, &base), 3);
        let mlx_q8 = LoadPreset {
            mlx_kv_bits: Some(8),
            ..base.clone()
        };
        assert_eq!(planned_trials_for(&mlx, &mlx_q8), 3);
    }

    #[test]
    fn moe_layer_candidates_scale_with_depth_and_handle_all_cpu() {
        assert_eq!(
            moe_layer_candidates(Some(MoeOffloadAction::FirstNLayers(12)), 24),
            vec![10, 14, 16]
        );
        assert_eq!(
            moe_layer_candidates(Some(MoeOffloadAction::FirstNLayers(40)), 92),
            vec![35, 45, 51]
        );
        assert_eq!(
            moe_layer_candidates(Some(MoeOffloadAction::AllCpu), 32),
            vec![24, 16]
        );
        assert!(moe_layer_candidates(Some(MoeOffloadAction::AllCpu), 3).is_empty());
        assert!(moe_layer_candidates(Some(MoeOffloadAction::None), 32).is_empty());
    }

    #[test]
    fn direct_io_and_mtp_variants_respect_offload_state() {
        let mut best = trial_with(Some(100.0), Some(10.0), true);
        assert!(direct_io_variant(&best, 64 * 1024 * 1024 * 1024).is_none());

        best.moe_action = Some(MoeOffloadAction::FirstNLayers(12));
        best.moe_cache_mib = Some(2048);
        best.host_expert_mib = Some(16_384);
        let dio_on =
            direct_io_variant(&best, 64 * 1024 * 1024 * 1024).expect("probe ForceOn from Auto");
        assert_eq!(dio_on.moe_direct_io, MoeDirectIoMode::ForceOn);
        assert_eq!(dio_on.moe_cache_mib, Some(2048));

        let dio_off =
            direct_io_variant(&best, 8 * 1024 * 1024 * 1024).expect("probe ForceOff when over RAM");
        assert_eq!(dio_off.moe_direct_io, MoeDirectIoMode::ForceOff);

        best.preset.moe_direct_io = MoeDirectIoMode::ForceOn;
        assert_eq!(
            direct_io_variant(&best, 64 * 1024 * 1024 * 1024).map(|p| p.moe_direct_io),
            Some(MoeDirectIoMode::ForceOff)
        );

        let mut model = dummy_model("mtp-m", ModelEngine::LlamaCpp, std::path::Path::new("."));
        assert!(mtp_variant(&model, &best).is_none());
        model.draft_path = Some(std::path::PathBuf::from("mtp.gguf"));
        let mtp_on = mtp_variant(&model, &best).expect("toggle MTP on");
        assert_eq!(mtp_on.speculative, SpeculativeMode::Mtp);
        best.moe_action = Some(MoeOffloadAction::AllCpu);
        assert!(mtp_variant(&model, &best).is_none(), "skip MTP on AllCpu");
    }

    #[test]
    fn kv_quant_probe_triggers_on_long_context_moe_or_partial_offload() {
        let mut p = LoadPreset::default();
        assert!(!should_try_kv_quant(&p, false));
        assert!(should_try_kv_quant(&p, true));
        p.context_length = KV_QUANT_CONTEXT_THRESHOLD;
        assert!(should_try_kv_quant(&p, false));
        p.context_length = 8192;
        p.gpu_layers = Some(20);
        assert!(should_try_kv_quant(&p, false));
        p.kv_cache_k = KvCacheQuant::Q8_0;
        assert!(!should_try_kv_quant(&p, true));
    }

    #[test]
    fn parses_mlx_sse_chunks_including_keepalive_and_usage() {
        assert_eq!(
            parse_mlx_sse_chunk(": keepalive 1/1"),
            MlxSseEvent::default()
        );
        let ev = parse_mlx_sse_chunk(
            r#"data: {"choices":[{"delta":{"role":"assistant","content":"Hi"}}]}"#,
        );
        assert!(ev.has_delta && !ev.done && ev.error.is_none());
        let usage = parse_mlx_sse_chunk(
            r#"data: {"choices":[],"usage":{"prompt_tokens":512,"completion_tokens":64}}"#,
        );
        assert_eq!(usage.prompt_tokens, Some(512));
        assert_eq!(usage.completion_tokens, Some(64));
        assert!(parse_mlx_sse_chunk("data: [DONE]").done);
        let err = parse_mlx_sse_chunk(r#"data: {"error":{"message":"OOM"}}"#);
        assert_eq!(err.error.as_deref(), Some("OOM"));
    }

    #[test]
    fn mlx_settings_without_effect_are_not_compared() {
        let mut vision = dummy_model("vl", ModelEngine::Mlx, std::path::Path::new("."));
        vision.mmproj_path = Some("mmproj".into());
        let err = validate_model(&vision, &LoadPreset::default()).expect_err("nothing to compare");
        assert!(err.to_string().contains("vision"), "{err}");

        let refused = format!(
            "{}, running without it: bad shape",
            enif_runtime::MLX_KV_QUANT_UNSUPPORTED
        );
        assert!(kv_quant_unsupported(&["Starting httpd".into(), refused]));
        assert!(!kv_quant_unsupported(&["Starting httpd".into()]));
    }

    #[test]
    fn mlx_reasoning_chunks_count_as_reply_tokens() {
        // As streamed by `mlx_lm.server` 0.32.2 for a model that reasons first.
        let ev = parse_mlx_sse_chunk(
            r#"data: {"id":"chatcmpl-1","object":"chat.completion.chunk","model":"default_model","choices":[{"index":0,"finish_reason":null,"delta":{"role":"assistant","reasoning":"Okay"}}]}"#,
        );
        assert!(ev.has_delta);
    }

    #[tokio::test]
    async fn mlx_measurement_suppresses_the_stop_tokens_of_the_model() {
        let dir = std::env::temp_dir().join(format!("enif-mlx-stop-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(mlx_stop_tokens(&dir).await.is_empty(), "no config files");
        for eos in [r#""</s>""#, r#"{"content": "</s>"}"#] {
            let tokenizer = format!(
                r#"{{"eos_token": {eos}, "added_tokens_decoder": {{"1": {{"content": "<s>"}}, "2": {{"content": "</s>"}}}}}}"#
            );
            std::fs::write(dir.join("tokenizer_config.json"), tokenizer).unwrap();
            assert_eq!(mlx_stop_tokens(&dir).await, vec![2], "{eos}");
        }
        std::fs::write(dir.join("config.json"), r#"{"eos_token_id": 151645}"#).unwrap();
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": [151645, 151643]}"#,
        )
        .unwrap();
        let ids = mlx_stop_tokens(&dir).await;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(ids, vec![151_643, 151_645]);

        let body = mlx_measure_body("Hello", DECODE_TOKENS, &ids);
        assert_eq!(body["max_tokens"], DECODE_TOKENS);
        assert_eq!(body["logit_bias"]["151643"], MLX_SUPPRESS_BIAS);
        assert_eq!(body["logit_bias"]["151645"], MLX_SUPPRESS_BIAS);
        let plain = mlx_measure_body("Hello", WARMUP_TOKENS, &[]);
        assert!(plain.get("logit_bias").is_none());
    }

    #[test]
    fn mlx_recommendation_ignores_gains_within_the_noise() {
        let mut s = status(vec![
            trial_with(Some(2100.0), Some(49.5), true),
            trial_with(Some(2130.0), Some(50.5), false),
            trial_with(Some(1500.0), Some(40.0), false),
        ]);
        s.engine = ModelEngine::Mlx;
        rank(&mut s);
        assert_eq!(s.best_balanced, Some(0));
        assert_eq!(s.best_replies, Some(0));
        assert_eq!(s.best_long_prompts, Some(0));

        s.trials[1] = trial_with(Some(2100.0), Some(80.0), false);
        rank(&mut s);
        assert_eq!(s.best_balanced, Some(1), "a clear gain is recommended");
        assert_eq!(s.best_replies, Some(1));
        assert_eq!(s.best_long_prompts, Some(0));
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
    async fn tuner_rejects_non_chat_and_unsupported_engines() {
        let dir = std::env::temp_dir().join(format!("enif-tuner-reject-{}", uuid::Uuid::new_v4()));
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
        let mut embed_model = dummy_model("embed/bge", ModelEngine::LlamaCpp, &dir);
        embed_model.metadata = Some(GgufMetadata {
            version: 3,
            tensor_count: 1,
            kv_count: 1,
            architecture: Some("bert".into()),
            name: None,
            author: None,
            file_type: None,
            quant_label: None,
            block_count: None,
            context_length: None,
            embedding_length: None,
            attention_head_count: None,
            attention_head_count_kv: None,
            feed_forward_length: None,
            attention_key_length: None,
            attention_value_length: None,
            expert_count: None,
            expert_used_count: None,
            expert_feed_forward_length: None,
            expert_shared_feed_forward_length: None,
            leading_dense_block_count: None,
            vocab_size: None,
            parameter_count: None,
            is_embedding_model: true,
            is_rerank_model: false,
            supports_vision: false,
            has_chat_template: false,
            split_count: None,
            split_index: None,
            full_attention_interval: None,
            kv_heads_per_layer: None,
            sliding_window: None,
            sliding_window_pattern: None,
            kv_lora_rank: None,
            rope_dimension_count: None,
            nextn_predict_layers: None,
            generates_audio: false,
            tensor_summary: None,
            tensors: Vec::new(),
        });
        let whisper_model = dummy_model("whisper/tiny", ModelEngine::WhisperCpp, &dir);
        let sd_model = dummy_model("sd/schnell", ModelEngine::StableDiffusionCpp, &dir);
        let onnx_model = dummy_model("onnx/kokoro", ModelEngine::Onnx, &dir);
        let mut rerank_model = dummy_model("rerank/bge-reranker", ModelEngine::LlamaCpp, &dir);
        rerank_model.id = "rerank/bge-reranker".into();
        let mut speech_model = dummy_model("tts/llama-tts", ModelEngine::LlamaCpp, &dir);
        speech_model.metadata = embed_model.metadata.clone().map(|mut m| {
            m.is_embedding_model = false;
            m.generates_audio = true;
            m
        });
        {
            let mut models = controller.state().models.write().await;
            models.extend([
                embed_model,
                whisper_model,
                sd_model,
                onnx_model,
                rerank_model,
                speech_model,
            ]);
        }
        for id in [
            "embed/bge",
            "whisper/tiny",
            "sd/schnell",
            "onnx/kokoro",
            "rerank/bge-reranker",
            "tts/llama-tts",
        ] {
            let err = controller
                .tuner()
                .start(controller.state(), id)
                .await
                .unwrap_err();
            assert!(
                matches!(err, TuneError::UnsupportedEngine(_)),
                "{id} returned {err:?}"
            );
        }

        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let mlx_model = dummy_model("mlx-community/Qwen3-4B-4bit", ModelEngine::Mlx, &dir);
            controller.state().models.write().await.push(mlx_model);
            let err = controller
                .tuner()
                .start(controller.state(), "mlx-community/Qwen3-4B-4bit")
                .await
                .unwrap_err();
            assert!(matches!(err, TuneError::UnsupportedEngine(_)));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
