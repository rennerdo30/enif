use std::path::{Path, PathBuf};

use enif_core::{
    BackendPreference, KvCacheQuant, LoadPreset, LocalModel, MlxParallelStrategy, MoeOffloadAction,
    MoePlan, SpeculativeMode, SplitMode, moe_layer_split, resolve_moe_plan,
};
use serde::{Deserialize, Serialize};

use crate::installer::RuntimeCapabilities;

#[derive(Debug, Clone, PartialEq)]
pub struct LaunchSpec {
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub moe_plan: Option<MoePlan>,
    /// Speculative decoding is actually switched on for this launch.
    pub speculative: bool,
    /// Settings Enif adjusted automatically, shown next to the loaded model.
    pub notes: Vec<LaunchNote>,
    /// HTTP readiness probe path on `http://127.0.0.1:<port>`.
    pub health_path: &'static str,
    /// Optional executable to spawn instead of `runtime.path` (e.g. `mlx.launch` for distributed MLX).
    pub executable_override: Option<PathBuf>,
}

impl Default for LaunchSpec {
    fn default() -> Self {
        Self {
            args: Vec::new(),
            env: Vec::new(),
            moe_plan: None,
            speculative: false,
            notes: Vec::new(),
            health_path: "/health",
            executable_override: None,
        }
    }
}

/// A setting Enif chose or changed on its own when starting a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaunchNote {
    /// MTP was asked for but every expert runs from system RAM, where drafts cost more than they save.
    MtpOffExpertsInRam,
    /// Some experts run from system RAM, so MTP drafts are kept short and confident.
    MtpLimitedExpertsInRam,
    /// Hybrid or sliding-window model: more prompt-cache checkpoints so follow-up turns reuse the cache.
    MoreCacheCheckpoints,
    /// Hot-expert pinning or profiling was requested, but the active `llama-server` build does not support it.
    MoePinUnsupported,
    /// Hot-expert pinning started in online warmup mode because no saved expert profile exists yet.
    MoePinWarmup,
    /// MLX KV cache quantization (`--kv-bits`) disables continuous batching in `mlx_lm.server`.
    MlxKvQuantDisablesBatching,
}

/// Draft tokens per step when some experts run from system RAM. Every rejected draft costs a pass
/// over the slow layers, so long drafts lose more than they gain.
const OFFLOADED_DRAFT_MAX: u32 = 2;
/// Minimum draft probability when some experts run from system RAM.
const OFFLOADED_DRAFT_P_MIN: &str = "0.7";
const DRAFT_P_MIN_FLAG: &str = "--spec-draft-p-min";
/// Prompt-cache checkpoints for hybrid and sliding-window models. Their cache cannot be cut back to
/// an arbitrary position, so llama.cpp restores from checkpoints; the default runs out quickly in
/// long agent conversations.
const HYBRID_CTX_CHECKPOINTS: u32 = 64;
const CTX_CHECKPOINTS_FLAG: &str = "--ctx-checkpoints";

/// Speculative-decoding arguments and why they differ from the preset, if they do.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeculativeArgs {
    pub args: Vec<String>,
    pub note: Option<LaunchNote>,
}

/// Abstraction over a local inference runtime backend so future engines can be swapped cleanly.
pub trait InferenceBackend: Send + Sync {
    fn kind(&self) -> BackendPreference;
    fn build_server_args(&self, model: &LocalModel, preset: &LoadPreset, port: u16) -> Vec<String>;
    fn build_launch_spec(
        &self,
        model: &LocalModel,
        preset: &LoadPreset,
        port: u16,
        available_vram_bytes: u64,
        available_ram_bytes: u64,
    ) -> LaunchSpec;
}

/// `llama-server` arguments for multi-token-prediction speculative decoding, if the preset asks
/// for it and the model has a draft file (`mtp-*.gguf`) or MTP heads inside the model.
///
/// MoE experts in system RAM change the trade-off: with all experts there (`-cmoe`) MTP is left
/// off, with some there (`-ncmoe`) drafts are capped at two tokens and need 70 % confidence,
/// unless the preset sets these itself.
pub fn speculative_args(
    model: &LocalModel,
    preset: &LoadPreset,
    offload: MoeOffloadAction,
) -> SpeculativeArgs {
    if preset.speculative == SpeculativeMode::Off {
        return SpeculativeArgs::default();
    }
    let has_mtp_heads = model
        .metadata
        .as_ref()
        .and_then(|m| m.nextn_predict_layers)
        .is_some_and(|n| n > 0);
    if model.draft_path.is_none() && !has_mtp_heads {
        return SpeculativeArgs::default();
    }
    if offload == MoeOffloadAction::AllCpu {
        return SpeculativeArgs {
            args: Vec::new(),
            note: Some(LaunchNote::MtpOffExpertsInRam),
        };
    }
    let mut args = Vec::new();
    if let Some(draft) = &model.draft_path {
        args.extend(["-md".to_string(), draft.to_string_lossy().to_string()]);
    }
    args.extend(["--spec-type".to_string(), "draft-mtp".to_string()]);
    let partly_offloaded = offload.is_offloading();
    let draft_max = match preset.spec_draft_max {
        Some(n) => Some(n.max(1)),
        None if partly_offloaded => Some(OFFLOADED_DRAFT_MAX),
        None => None,
    };
    if let Some(n) = draft_max {
        args.extend(["--spec-draft-n-max".to_string(), n.to_string()]);
    }
    let mut note = None;
    if partly_offloaded && preset.spec_draft_max.is_none() {
        note = Some(LaunchNote::MtpLimitedExpertsInRam);
        if !has_flag(&preset.extra_args, DRAFT_P_MIN_FLAG) {
            args.extend([
                DRAFT_P_MIN_FLAG.to_string(),
                OFFLOADED_DRAFT_P_MIN.to_string(),
            ]);
        }
    }
    SpeculativeArgs { args, note }
}

/// Whether the user's extra arguments already set `flag` (as `--flag value` or `--flag=value`).
fn has_flag(extra_args: &[String], flag: &str) -> bool {
    extra_args.iter().any(|arg| {
        arg.split_whitespace().any(|part| {
            part == flag
                || part
                    .strip_prefix(flag)
                    .is_some_and(|rest| rest.starts_with('='))
        })
    })
}

/// Hybrid (recurrent + attention) and sliding-window models keep a cache that cannot be trimmed to
/// any position, so prompt reuse depends on checkpoints.
fn needs_cache_checkpoints(model: &LocalModel) -> bool {
    model.metadata.as_ref().is_some_and(|m| {
        m.full_attention_interval.is_some_and(|n| n > 1) || m.sliding_window.is_some()
    })
}

/// Deterministic per-model path for saved MoE expert routing profiles (`--moe-expert-stats` / `--moe-pin`).
pub fn expert_stats_path(dir: &Path, model_id: &str) -> PathBuf {
    let safe: String = model_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = safe.trim_matches('_');
    let stem = if trimmed.is_empty() { "model" } else { trimmed };
    dir.join(format!("{stem}.txt"))
}

#[derive(Debug, Clone)]
pub struct LlamaServerBackend {
    pub backend: BackendPreference,
    /// Free memory per discrete GPU, for layer splits across several GPUs.
    pub gpu_free_bytes: Vec<u64>,
    /// Optional capabilities probed from the active `llama-server` binary.
    pub capabilities: RuntimeCapabilities,
    /// Directory where per-model MoE expert stats profiles are stored.
    pub expert_stats_dir: Option<PathBuf>,
}

impl LlamaServerBackend {
    pub fn new(backend: BackendPreference) -> Self {
        Self {
            backend,
            gpu_free_bytes: Vec::new(),
            capabilities: RuntimeCapabilities::default(),
            expert_stats_dir: None,
        }
    }

    pub fn with_gpus(mut self, gpu_free_bytes: Vec<u64>) -> Self {
        self.gpu_free_bytes = gpu_free_bytes;
        self
    }

    pub fn with_capabilities(mut self, capabilities: RuntimeCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    pub fn with_expert_stats_dir(mut self, dir: PathBuf) -> Self {
        self.expert_stats_dir = Some(dir);
        self
    }
}

impl InferenceBackend for LlamaServerBackend {
    fn kind(&self) -> BackendPreference {
        self.backend
    }

    fn build_server_args(&self, model: &LocalModel, preset: &LoadPreset, port: u16) -> Vec<String> {
        self.build_launch_spec(model, preset, port, 0, 0).args
    }

    fn build_launch_spec(
        &self,
        model: &LocalModel,
        preset: &LoadPreset,
        port: u16,
        available_vram_bytes: u64,
        available_ram_bytes: u64,
    ) -> LaunchSpec {
        let reranking_mode = preset.reranking || model.is_rerank();
        let embedding_mode = !reranking_mode && (preset.embeddings || model.is_embedding());
        let batch_size = preset.batch_size.max(64);
        // Non-causal encoder models (embedding/rerank) in llama.cpp require `ubatch >= batch`
        // so full sequences fit inside a single physical batch without tripping `n_tokens > n_ubatch`.
        let ubatch_size = if reranking_mode || embedding_mode {
            preset.ubatch_size.max(batch_size)
        } else {
            preset.ubatch_size.max(32)
        };
        let mut args = vec![
            "-m".to_string(),
            model.path.to_string_lossy().to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
            "--alias".to_string(),
            model.id.clone(),
            "-c".to_string(),
            preset.context_length.max(512).to_string(),
            "-b".to_string(),
            batch_size.to_string(),
            "-ub".to_string(),
            ubatch_size.to_string(),
            "--metrics".to_string(),
        ];

        // Where MoE experts live decides how speculative decoding is set up, so plan that first.
        let plan = resolve_moe_plan(
            model.total_bytes,
            model.metadata.as_ref(),
            preset,
            available_vram_bytes,
            available_ram_bytes,
            self.backend,
        );
        let mut notes = Vec::new();

        // `-np` only when set: left alone, llama.cpp picks the slot count and shares one KV cache.
        // Speculative decoding runs with a single slot.
        let speculative = speculative_args(model, preset, plan.action);
        notes.extend(speculative.note);
        let speculative_on = !speculative.args.is_empty();
        if speculative_on {
            args.extend(["-np".to_string(), "1".to_string()]);
            args.extend(speculative.args);
        } else if let Some(slots) = preset.parallel_slots {
            args.extend(["-np".to_string(), slots.max(1).to_string()]);
        }
        let checkpointed = needs_cache_checkpoints(model);
        if checkpointed && !has_flag(&preset.extra_args, CTX_CHECKPOINTS_FLAG) {
            args.extend([
                CTX_CHECKPOINTS_FLAG.to_string(),
                HYBRID_CTX_CHECKPOINTS.to_string(),
            ]);
            notes.push(LaunchNote::MoreCacheCheckpoints);
        }
        if let Some(chunk) = preset.cache_reuse.filter(|n| *n > 0 && !checkpointed) {
            args.extend(["--cache-reuse".to_string(), chunk.to_string()]);
        }
        if let Some(mib) = preset.prompt_cache_ram_mib {
            args.extend(["--cache-ram".to_string(), mib.to_string()]);
        }
        if preset.kv_unified {
            args.push("--kv-unified".to_string());
        }
        for (flag, value) in [
            ("--temp", preset.temperature.map(|v| v.to_string())),
            ("--top-p", preset.top_p.map(|v| v.to_string())),
            ("--top-k", preset.top_k.map(|v| v.to_string())),
            ("--min-p", preset.min_p.map(|v| v.to_string())),
            (
                "--presence-penalty",
                preset.presence_penalty.map(|v| v.to_string()),
            ),
            (
                "--repeat-penalty",
                preset.repeat_penalty.map(|v| v.to_string()),
            ),
        ] {
            if let Some(value) = value {
                args.extend([flag.to_string(), value]);
            }
        }

        let ngl = if self.backend == BackendPreference::Cpu {
            0
        } else {
            preset.gpu_layers.unwrap_or(999)
        };
        args.push("-ngl".to_string());
        args.push(ngl.to_string());

        if preset.flash_attention {
            args.push("-fa".to_string());
            args.push("on".to_string());
        } else {
            args.push("-fa".to_string());
            args.push("off".to_string());
        }

        if preset.kv_cache_k != KvCacheQuant::F16 {
            args.push("--cache-type-k".to_string());
            args.push(preset.kv_cache_k.cli_value().to_string());
        }
        if preset.kv_cache_v != KvCacheQuant::F16 {
            args.push("--cache-type-v".to_string());
            args.push(preset.kv_cache_v.cli_value().to_string());
        }

        if let Some(threads) = preset.threads
            && threads > 0
        {
            args.push("-t".to_string());
            args.push(threads.to_string());
        }

        if !preset.mmap {
            args.push("--no-mmap".to_string());
        }
        if preset.mlock {
            args.push("--mlock".to_string());
        }

        if let Some(rope) = preset.rope_scaling.cli_value() {
            args.push("--rope-scaling".to_string());
            args.push(rope.to_string());
        }
        if let Some(base) = preset.rope_freq_base {
            args.push("--rope-freq-base".to_string());
            args.push(base.to_string());
        }
        if let Some(scale) = preset.rope_freq_scale {
            args.push("--rope-freq-scale".to_string());
            args.push(scale.to_string());
        }

        args.push("--split-mode".to_string());
        args.push(preset.split_mode.cli_value().to_string());

        if reranking_mode {
            args.push("--reranking".to_string());
        } else if embedding_mode {
            args.push("--embeddings".to_string());
        }

        if let Some(mmproj) = &model.mmproj_path {
            args.push("--mmproj".to_string());
            args.push(mmproj.to_string_lossy().to_string());
        }

        let explicit_split = preset
            .tensor_split
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let split = explicit_split.or_else(|| match plan.action {
            MoeOffloadAction::FirstNLayers(n) if preset.split_mode == SplitMode::Layer => {
                moe_layer_split(model.metadata.as_ref(), n, &self.gpu_free_bytes).map(|counts| {
                    counts
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                })
            }
            _ => None,
        });
        if let Some(ts) = split {
            args.push("--tensor-split".to_string());
            args.push(ts);
        }

        let mut env = Vec::new();
        match plan.action {
            MoeOffloadAction::None => {}
            MoeOffloadAction::AllCpu => {
                args.push("-cmoe".to_string());
            }
            MoeOffloadAction::FirstNLayers(n) => {
                args.push("-ncmoe".to_string());
                args.push(n.to_string());
            }
        }
        let mut moe_cache_or_pin_active = false;
        if plan.action.is_offloading() && plan.cache_mib > 0 {
            moe_cache_or_pin_active = true;
            args.push("--moe-cache-mib".to_string());
            args.push(plan.cache_mib.to_string());
            if plan.cpu_share > 0.001 {
                args.push("--moe-cache-cpu-share".to_string());
                args.push(format!("{:.2}", plan.cpu_share));
            }
        }
        if plan.action.is_offloading() {
            let wants_pin = plan.pin_mib > 0;
            let wants_stats = preset.moe_expert_stats || wants_pin;
            if (wants_pin || wants_stats) && !self.capabilities.moe_pin {
                notes.push(LaunchNote::MoePinUnsupported);
            } else if self.capabilities.moe_pin {
                let stats_file = self
                    .expert_stats_dir
                    .as_deref()
                    .map(|dir| expert_stats_path(dir, &model.id));
                if wants_stats
                    && let Some(ref path) = stats_file
                    && !has_flag(&preset.extra_args, "--moe-expert-stats")
                {
                    args.push("--moe-expert-stats".to_string());
                    args.push(path.to_string_lossy().to_string());
                }
                if wants_pin {
                    moe_cache_or_pin_active = true;
                    if !has_flag(&preset.extra_args, "--moe-pin-mib") {
                        args.push("--moe-pin-mib".to_string());
                        args.push(plan.pin_mib.to_string());
                    }
                    let has_saved_profile = stats_file
                        .as_deref()
                        .is_some_and(|p| p.metadata().map(|m| m.len() > 0).unwrap_or(false));
                    if has_saved_profile
                        && let Some(ref path) = stats_file
                        && !has_flag(&preset.extra_args, "--moe-pin")
                    {
                        args.push("--moe-pin".to_string());
                        args.push(path.to_string_lossy().to_string());
                    } else if !has_flag(&preset.extra_args, "--moe-pin") {
                        if let Some(warmup) = preset.moe_pin_warmup
                            && !has_flag(&preset.extra_args, "--moe-pin-warmup")
                        {
                            args.push("--moe-pin-warmup".to_string());
                            args.push(warmup.max(1).to_string());
                        }
                        notes.push(LaunchNote::MoePinWarmup);
                    }
                }
            }
        }
        // On ARM64 / Apple Silicon Metal, llama.cpp automatically repacks host MoE experts into
        // `CPU_REPACK` buffers unless `--no-repack` is passed, which silently disables the MoE
        // GPU cache, hot-expert pinning, and Direct I/O while burning ~100s repacking into swap.
        if moe_cache_or_pin_active
            && (self.backend == BackendPreference::Metal || cfg!(target_arch = "aarch64"))
            && !has_flag(&preset.extra_args, "--no-repack")
            && !has_flag(&preset.extra_args, "-nr")
        {
            args.push("--no-repack".to_string());
        }
        if let Some(dio_val) = plan.direct_io.env_value() {
            env.push(("LLAMA_MOE_CACHE_DIRECT_IO".to_string(), dio_val.to_string()));
        }

        if !has_flag(&preset.extra_args, "--rpc") {
            let valid_rpc: Vec<&str> = preset
                .rpc_servers
                .iter()
                .map(|s| s.trim())
                .filter(|s| {
                    !s.is_empty()
                        && !s.starts_with('-')
                        && !s.chars().any(|c| c.is_whitespace() || c.is_control())
                })
                .collect();
            if !valid_rpc.is_empty() {
                args.push("--rpc".to_string());
                args.push(valid_rpc.join(","));
            }
        }

        for extra in &preset.extra_args {
            if !extra.trim().is_empty() {
                args.push(extra.clone());
            }
        }

        let moe_plan = (plan.is_moe || plan.action.is_offloading()).then_some(plan);
        LaunchSpec {
            args,
            env,
            moe_plan,
            speculative: speculative_on,
            notes,
            health_path: "/health",
            executable_override: None,
        }
    }
}

/// Speech-to-text backend backed by `whisper.cpp`'s `whisper-server`.
pub struct WhisperServerBackend {
    pub backend: BackendPreference,
}

impl WhisperServerBackend {
    pub fn new(backend: BackendPreference) -> Self {
        Self { backend }
    }
}

impl InferenceBackend for WhisperServerBackend {
    fn kind(&self) -> BackendPreference {
        self.backend
    }

    fn build_server_args(&self, model: &LocalModel, preset: &LoadPreset, port: u16) -> Vec<String> {
        self.build_launch_spec(model, preset, port, 0, 0).args
    }

    fn build_launch_spec(
        &self,
        model: &LocalModel,
        preset: &LoadPreset,
        port: u16,
        _available_vram_bytes: u64,
        _available_ram_bytes: u64,
    ) -> LaunchSpec {
        let mut args = vec![
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
            "-m".to_string(),
            model.path.to_string_lossy().to_string(),
            "--convert".to_string(),
        ];
        if let Some(threads) = preset.threads
            && threads > 0
        {
            args.extend(["-t".to_string(), threads.to_string()]);
        }
        if self.backend == BackendPreference::Cpu || preset.gpu_layers == Some(0) {
            args.push("-ng".to_string());
        } else if preset.flash_attention {
            args.push("-fa".to_string());
        }
        if let Some(lang) = preset
            .whisper_language
            .as_deref()
            .map(str::trim)
            .filter(|l| !l.is_empty())
        {
            args.extend(["-l".to_string(), lang.to_string()]);
        } else {
            args.extend(["-l".to_string(), "auto".to_string()]);
        }
        for extra in &preset.extra_args {
            if !extra.trim().is_empty() {
                args.push(extra.clone());
            }
        }
        LaunchSpec {
            args,
            env: Vec::new(),
            moe_plan: None,
            speculative: false,
            notes: Vec::new(),
            health_path: "/health",
            executable_override: None,
        }
    }
}

/// Managed ONNX Runtime engine: runs as `<enif> onnx-serve --ort-lib <lib> --device <dev> ...`.
pub struct OnnxBackend {
    pub backend: BackendPreference,
    pub library_path: PathBuf,
    pub cuda_device_index: Option<i32>,
}

impl OnnxBackend {
    pub fn new(backend: BackendPreference, library_path: PathBuf) -> Self {
        Self {
            backend,
            library_path,
            cuda_device_index: None,
        }
    }

    pub fn with_cuda_device_index(mut self, index: Option<i32>) -> Self {
        self.cuda_device_index = index;
        self
    }

    fn cpu_threads() -> u32 {
        std::thread::available_parallelism()
            .ok()
            .and_then(|n| u32::try_from(n.get()).ok())
            .unwrap_or(1)
    }

    /// Resolves the `--device` value (`cpu`, `cuda`, `cuda:<idx>`, `coreml`, `directml`) for `model` and `preset`.
    pub fn resolved_device(&self, model: &LocalModel, preset: &LoadPreset) -> String {
        if !model.onnx_uses_gpu(preset, self.backend) {
            return "cpu".to_string();
        }
        match self.backend {
            BackendPreference::Cuda => match self.cuda_device_index {
                Some(idx) if idx > 0 => format!("cuda:{idx}"),
                _ => "cuda".to_string(),
            },
            BackendPreference::Metal => "coreml".to_string(),
            BackendPreference::Vulkan if cfg!(target_os = "windows") => "directml".to_string(),
            _ => "cpu".to_string(),
        }
    }
}

impl InferenceBackend for OnnxBackend {
    fn kind(&self) -> BackendPreference {
        self.backend
    }

    fn build_server_args(&self, model: &LocalModel, preset: &LoadPreset, port: u16) -> Vec<String> {
        self.build_launch_spec(model, preset, port, 0, 0).args
    }

    fn build_launch_spec(
        &self,
        model: &LocalModel,
        preset: &LoadPreset,
        port: u16,
        _available_vram_bytes: u64,
        _available_ram_bytes: u64,
    ) -> LaunchSpec {
        let device = self.resolved_device(model, preset);
        let serve = enif_core::onnx::OnnxServeArgs::new(
            model.path.clone(),
            model.id.clone(),
            port,
            preset.onnx_threads(Self::cpu_threads()) as usize,
            preset.onnx_parallel() as usize,
            self.library_path.clone(),
            device,
        );
        let mut args = vec![enif_core::onnx::CHILD_COMMAND.to_string()];
        args.extend(serve.to_args());
        #[cfg(unix)]
        let env = {
            let mut env = Vec::new();
            if let Some(lib_dir) = self.library_path.parent() {
                let var = if cfg!(target_os = "macos") {
                    "DYLD_LIBRARY_PATH"
                } else {
                    "LD_LIBRARY_PATH"
                };
                let mut paths = vec![lib_dir.to_path_buf()];
                if let Some(existing) = std::env::var_os(var) {
                    paths.extend(std::env::split_paths(&existing));
                }
                if let Ok(joined) = std::env::join_paths(paths) {
                    env.push((var.to_string(), joined.to_string_lossy().into_owned()));
                }
            }
            env
        };
        #[cfg(not(unix))]
        let env = Vec::new();
        LaunchSpec {
            args,
            env,
            health_path: enif_core::onnx::HEALTH_PATH,
            ..LaunchSpec::default()
        }
    }
}

/// Image generation backend backed by `stable-diffusion.cpp`'s `sd-server`.
pub struct SdServerBackend {
    pub backend: BackendPreference,
}

impl SdServerBackend {
    pub fn new(backend: BackendPreference) -> Self {
        Self { backend }
    }
}

impl InferenceBackend for SdServerBackend {
    fn kind(&self) -> BackendPreference {
        self.backend
    }

    fn build_server_args(&self, model: &LocalModel, preset: &LoadPreset, port: u16) -> Vec<String> {
        self.build_launch_spec(model, preset, port, 0, 0).args
    }

    fn build_launch_spec(
        &self,
        model: &LocalModel,
        preset: &LoadPreset,
        port: u16,
        _available_vram_bytes: u64,
        _available_ram_bytes: u64,
    ) -> LaunchSpec {
        let mut args = vec![
            "--listen-ip".to_string(),
            "127.0.0.1".to_string(),
            "--listen-port".to_string(),
            port.to_string(),
        ];
        if let Some(comp) = model.sd_components.as_ref().filter(|c| c.has_any()) {
            args.extend([
                "--diffusion-model".to_string(),
                model.path.to_string_lossy().to_string(),
            ]);
            if let Some(vae) = &comp.vae_path {
                args.extend(["--vae".to_string(), vae.to_string_lossy().to_string()]);
            }
            if let Some(clip_l) = &comp.clip_l_path {
                args.extend(["--clip_l".to_string(), clip_l.to_string_lossy().to_string()]);
            }
            if let Some(clip_g) = &comp.clip_g_path {
                args.extend(["--clip_g".to_string(), clip_g.to_string_lossy().to_string()]);
            }
            if let Some(t5) = &comp.t5xxl_path {
                args.extend(["--t5xxl".to_string(), t5.to_string_lossy().to_string()]);
            }
            if let Some(llm) = &comp.llm_path {
                args.extend(["--llm".to_string(), llm.to_string_lossy().to_string()]);
            }
        } else {
            args.extend(["-m".to_string(), model.path.to_string_lossy().to_string()]);
        }
        if let Some(threads) = preset.threads
            && threads > 0
        {
            args.extend(["-t".to_string(), threads.to_string()]);
        }
        if preset.flash_attention {
            args.push("--diffusion-fa".to_string());
        }
        if preset.sd_offload_to_cpu {
            args.push("--offload-to-cpu".to_string());
        }
        if preset.sd_vae_tiling {
            args.push("--vae-tiling".to_string());
        }
        if let Some(steps) = preset.sd_steps
            && steps > 0
        {
            args.extend(["--steps".to_string(), steps.to_string()]);
        }
        if let Some(cfg) = preset.sd_cfg_scale
            && cfg.is_finite()
            && cfg > 0.0
        {
            args.extend(["--cfg-scale".to_string(), cfg.to_string()]);
        }
        for extra in &preset.extra_args {
            if !extra.trim().is_empty() {
                args.push(extra.clone());
            }
        }
        LaunchSpec {
            args,
            env: Vec::new(),
            moe_plan: None,
            speculative: false,
            notes: Vec::new(),
            health_path: "/v1/models",
            executable_override: None,
        }
    }
}

/// Apple Silicon MLX backend backed by `mlx_lm.server` / `mlx_vlm.server` (via `enif_mlx_server.py` launcher).
pub struct MlxServerBackend {
    pub backend: BackendPreference,
    pub python_path: Option<PathBuf>,
    pub launcher_path: Option<PathBuf>,
}

/// Token from which `mlx_lm.server` quantizes the KV cache (`--quantized-kv-start`).
const MLX_QUANTIZED_KV_START: u32 = 0;
/// Model types whose `mlx-lm` code computes with the cached tensors itself.
const MLX_DIRECT_CACHE_MODELS: [&str; 1] = ["plamo2"];

/// Whether `mlx-lm` can quantize the KV cache of the model in `dir`. Models with compressed
/// (multi-head latent) attention, such as DeepSeek V3, compute with the cached tensors
/// themselves, and every request fails once those are quantized.
fn mlx_kv_cache_quantizable(dir: &Path) -> bool {
    let config: Option<serde_json::Value> = std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let Some(config) = config else { return true };
    let unsupported = |c: &serde_json::Value| {
        c.get("kv_lora_rank")
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|rank| rank > 0)
            || c.get("model_type")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|t| MLX_DIRECT_CACHE_MODELS.contains(&t))
    };
    !unsupported(&config) && !config.get("text_config").is_some_and(unsupported)
}

const MLX_PROTECTED_FLAGS: [&str; 3] = ["--host", "--port", "--model"];

fn append_validated_mlx_extra_args(dst: &mut Vec<String>, extra_args: &[String]) {
    let mut skip_next_value = false;
    for raw in extra_args {
        let arg = raw.trim();
        if arg.is_empty() {
            continue;
        }
        if skip_next_value {
            skip_next_value = false;
            if !arg.starts_with('-') {
                continue;
            }
        }
        if MLX_PROTECTED_FLAGS.contains(&arg) {
            tracing::warn!("Ignoring unsafe MLX extra_args override '{arg}'");
            skip_next_value = true;
            continue;
        }
        if MLX_PROTECTED_FLAGS.iter().any(|flag| {
            arg.strip_prefix(flag)
                .is_some_and(|rest| rest.starts_with('='))
        }) {
            tracing::warn!("Ignoring unsafe MLX extra_args override '{arg}'");
            continue;
        }
        dst.push(raw.clone());
    }
}

impl MlxServerBackend {
    pub fn new(
        backend: BackendPreference,
        python_path: Option<PathBuf>,
        launcher_path: Option<PathBuf>,
    ) -> Self {
        Self {
            backend,
            python_path,
            launcher_path,
        }
    }

    fn locate_mlx_launch(python_path: Option<&Path>) -> PathBuf {
        if let Some(py) = python_path
            && let Some(dir) = py.parent()
        {
            let sibling = dir.join("mlx.launch");
            if sibling.is_file() {
                return sibling;
            }
            if dir.file_name().and_then(|n| n.to_str()) == Some("bin") {
                return sibling;
            }
        }
        PathBuf::from("mlx.launch")
    }
}

impl InferenceBackend for MlxServerBackend {
    fn kind(&self) -> BackendPreference {
        self.backend
    }

    fn build_server_args(&self, model: &LocalModel, preset: &LoadPreset, port: u16) -> Vec<String> {
        self.build_launch_spec(model, preset, port, 0, 0).args
    }

    fn build_launch_spec(
        &self,
        model: &LocalModel,
        preset: &LoadPreset,
        port: u16,
        _available_vram_bytes: u64,
        _available_ram_bytes: u64,
    ) -> LaunchSpec {
        let model_dir = std::fs::canonicalize(&model.path).unwrap_or_else(|_| model.path.clone());
        let mut base_args = Vec::new();
        if let Some(launcher) = &self.launcher_path {
            base_args.push(launcher.to_string_lossy().to_string());
        } else {
            base_args.extend(["-m".to_string(), "mlx_lm".to_string(), "server".to_string()]);
        }
        base_args.extend([
            "--model".to_string(),
            model_dir.to_string_lossy().to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
        ]);

        let dist_target = preset
            .mlx_distributed
            .as_ref()
            .filter(|d| d.enabled)
            .and_then(|dist| {
                let valid_hosts: Vec<String> = dist
                    .hosts
                    .iter()
                    .map(|s| s.trim())
                    .filter(|s| {
                        !s.is_empty()
                            && !s.starts_with('-')
                            && !s.chars().any(|c| c.is_whitespace() || c.is_control())
                    })
                    .map(ToString::to_string)
                    .collect();
                let valid_hostfile = dist.hostfile.as_ref().filter(|hf| {
                    let s = hf.to_string_lossy();
                    !s.trim().is_empty()
                        && !s.trim_start().starts_with('-')
                        && !s.chars().any(|c| c.is_control())
                });
                (valid_hostfile.is_some() || valid_hosts.len() > 1).then_some((
                    dist.backend,
                    dist.strategy,
                    valid_hosts,
                    valid_hostfile,
                ))
            });
        let is_distributed = dist_target.is_some();

        let mut notes = Vec::new();
        let kv_bits = preset.mlx_kv_bits.filter(|bits| {
            let supported = mlx_kv_cache_quantizable(&model_dir);
            if !supported {
                tracing::warn!(
                    "Ignoring the {bits}-bit KV cache setting for '{}': mlx-lm cannot quantize the cache of this architecture",
                    model.id
                );
            }
            supported
        });
        if let Some(bits) = kv_bits {
            if matches!(bits, 2 | 3 | 4 | 6 | 8) {
                base_args.extend(["--kv-bits".to_string(), bits.to_string()]);
                if let Some(group_size) = preset.mlx_kv_group_size
                    && group_size > 0
                {
                    base_args.extend(["--kv-group-size".to_string(), group_size.to_string()]);
                }
                // By default the server only quantizes from token 5000 on. Memory planning counts
                // on a quantized cache from the start. Enif's launcher keeps caches that cannot be
                // quantized from failing; without it, leave the server's default.
                if self.launcher_path.is_some() {
                    base_args.extend([
                        "--quantized-kv-start".to_string(),
                        MLX_QUANTIZED_KV_START.to_string(),
                    ]);
                }
            }
            notes.push(LaunchNote::MlxKvQuantDisablesBatching);
        }

        if let Some(adapter) = preset
            .mlx_adapter_path
            .as_ref()
            .filter(|p| !p.as_os_str().is_empty())
        {
            if is_distributed {
                tracing::warn!(
                    "Skipping --adapter-path '{}' for '{}' because mlx_lm.server rejects adapters in distributed mode",
                    adapter.display(),
                    model.id
                );
            } else {
                base_args.extend([
                    "--adapter-path".to_string(),
                    adapter.to_string_lossy().to_string(),
                ]);
            }
        }

        if let Some(draft) = preset
            .mlx_draft_model
            .as_ref()
            .filter(|p| !p.as_os_str().is_empty())
        {
            if is_distributed {
                tracing::warn!(
                    "Skipping --draft-model '{}' for '{}' because mlx_lm.server rejects speculative decoding in distributed mode",
                    draft.display(),
                    model.id
                );
            } else {
                base_args.extend([
                    "--draft-model".to_string(),
                    draft.to_string_lossy().to_string(),
                ]);
                if let Some(n) = preset.spec_draft_max.filter(|&n| n > 0) {
                    base_args.extend(["--num-draft-tokens".to_string(), n.to_string()]);
                }
            }
        }

        if let Some(size) = preset.mlx_prompt_cache_size {
            base_args.extend(["--prompt-cache-size".to_string(), size.to_string()]);
        }
        if let Some(mib) = preset.mlx_prompt_cache_bytes_mib {
            let bytes = u64::from(mib).saturating_mul(1024 * 1024);
            base_args.extend(["--prompt-cache-bytes".to_string(), bytes.to_string()]);
        }
        if preset.mlx_trust_remote_code {
            base_args.push("--trust-remote-code".to_string());
        }
        if let Some(template) = preset
            .mlx_chat_template
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            base_args.extend(["--chat-template".to_string(), template.to_string()]);
        }

        for (flag, value) in [
            ("--temp", preset.temperature.map(|v| v.to_string())),
            ("--top-p", preset.top_p.map(|v| v.to_string())),
            ("--top-k", preset.top_k.map(|v| v.to_string())),
            ("--min-p", preset.min_p.map(|v| v.to_string())),
        ] {
            if let Some(value) = value {
                base_args.extend([flag.to_string(), value]);
            }
        }

        append_validated_mlx_extra_args(&mut base_args, &preset.extra_args);

        let mut env = vec![("HF_HUB_OFFLINE".to_string(), "1".to_string())];
        if let Some(cache_mib) = preset.mlx_cache_limit_mib {
            let cache_bytes = u64::from(cache_mib).saturating_mul(1024 * 1024);
            env.push((
                "ENIF_MLX_CACHE_LIMIT_BYTES".to_string(),
                cache_bytes.to_string(),
            ));
        }
        if model.supports_vision() {
            env.push(("ENIF_MLX_VLM".to_string(), "1".to_string()));
        }

        let mut executable_override = None;
        let args = if let Some((backend, strategy, valid_hosts, valid_hostfile)) = dist_target {
            if strategy == MlxParallelStrategy::Pipeline {
                base_args.push("--pipeline".to_string());
            }
            let py = self
                .python_path
                .clone()
                .unwrap_or_else(|| PathBuf::from("python"));
            executable_override = Some(Self::locate_mlx_launch(self.python_path.as_deref()));
            let mut launch_args = Vec::new();
            if let Some(cli_backend) = backend.cli_value() {
                launch_args.extend(["--backend".to_string(), cli_backend.to_string()]);
            }
            if let Some(hostfile) = valid_hostfile {
                launch_args.extend([
                    "--hostfile".to_string(),
                    hostfile.to_string_lossy().to_string(),
                ]);
            } else {
                launch_args.extend(["--hosts".to_string(), valid_hosts.join(",")]);
            }
            for (k, v) in &env {
                launch_args.extend(["--env".to_string(), format!("{k}={v}")]);
            }
            launch_args.push("--".to_string());
            launch_args.push(py.to_string_lossy().to_string());
            launch_args.extend(base_args);
            launch_args
        } else {
            base_args
        };

        LaunchSpec {
            args,
            env,
            moe_plan: None,
            speculative: false,
            notes,
            health_path: "/health",
            executable_override,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn builds_complete_llama_server_cli_args() {
        let model = LocalModel {
            id: "demo/model-Q4_K_M".into(),
            display_name: "Demo".into(),
            path: PathBuf::from("models/demo.gguf"),
            shard_paths: vec![PathBuf::from("models/demo.gguf")],
            total_bytes: 4_000_000_000,
            modified_at: None,
            quant: Some("Q4_K_M".into()),
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: None,
            engine: enif_core::ModelEngine::LlamaCpp,
            sd_components: None,
            onnx: None,
        };
        let preset = LoadPreset {
            gpu_layers: Some(33),
            context_length: 16384,
            kv_cache_k: KvCacheQuant::Q8_0,
            kv_cache_v: KvCacheQuant::Q8_0,
            mmap: false,
            ..Default::default()
        };

        let backend = LlamaServerBackend::new(BackendPreference::Vulkan);
        let args = backend.build_server_args(&model, &preset, 49152);
        assert!(args.windows(2).any(|w| w == ["-ngl", "33"]));
        assert!(args.windows(2).any(|w| w == ["-c", "16384"]));
        assert!(args.windows(2).any(|w| w == ["--cache-type-k", "q8_0"]));
        assert!(args.contains(&"--no-mmap".to_string()));
        assert!(!args.contains(&"-cmoe".to_string()));
    }

    const GIB: u64 = 1024 * 1024 * 1024;

    fn has_pair(args: &[String], flag: &str, value: &str) -> bool {
        args.windows(2).any(|w| w[0] == flag && w[1] == value)
    }

    #[test]
    fn mtp_follows_where_moe_experts_live() {
        use enif_core::MoeOffloadMode;

        let mut model = moe_model();
        if let Some(meta) = model.metadata.as_mut() {
            meta.nextn_predict_layers = Some(1);
        }
        let backend = LlamaServerBackend::new(BackendPreference::Vulkan);
        let mtp = LoadPreset {
            speculative: SpeculativeMode::Mtp,
            ..Default::default()
        };

        // Everything on the GPU: plain MTP, one slot.
        let on_gpu = LoadPreset {
            moe_offload: MoeOffloadMode::Off,
            ..mtp.clone()
        };
        let spec = backend.build_launch_spec(&model, &on_gpu, 1, 64 * GIB, 64 * GIB);
        assert!(spec.speculative);
        assert!(has_pair(&spec.args, "--spec-type", "draft-mtp"));
        assert!(has_pair(&spec.args, "-np", "1"));
        assert!(!spec.args.iter().any(|a| a == "--spec-draft-n-max"));
        assert!(spec.notes.is_empty());

        // All experts in RAM: MTP stays off and the slot count is left to llama.cpp.
        let all_cpu = LoadPreset {
            moe_offload: MoeOffloadMode::AllCpu,
            ..mtp.clone()
        };
        let spec = backend.build_launch_spec(&model, &all_cpu, 1, 16 * GIB, 64 * GIB);
        assert!(!spec.speculative);
        assert!(!spec.args.iter().any(|a| a == "--spec-type" || a == "-np"));
        assert_eq!(spec.notes, vec![LaunchNote::MtpOffExpertsInRam]);

        // Some experts in RAM: short, confident drafts.
        let some_cpu = LoadPreset {
            moe_offload: MoeOffloadMode::FirstNLayers,
            moe_cpu_layers: Some(10),
            ..mtp.clone()
        };
        let spec = backend.build_launch_spec(&model, &some_cpu, 1, 16 * GIB, 64 * GIB);
        assert!(spec.speculative);
        assert!(has_pair(&spec.args, "--spec-draft-n-max", "2"));
        assert!(has_pair(&spec.args, "--spec-draft-p-min", "0.7"));
        assert_eq!(spec.notes, vec![LaunchNote::MtpLimitedExpertsInRam]);

        // The preset's own draft length wins.
        let explicit = LoadPreset {
            spec_draft_max: Some(4),
            ..some_cpu
        };
        let spec = backend.build_launch_spec(&model, &explicit, 1, 16 * GIB, 64 * GIB);
        assert!(has_pair(&spec.args, "--spec-draft-n-max", "4"));
        assert!(!spec.args.iter().any(|a| a == "--spec-draft-p-min"));
        assert!(spec.notes.is_empty());
    }

    #[test]
    fn hybrid_and_sliding_window_models_get_more_cache_checkpoints() {
        let backend = LlamaServerBackend::new(BackendPreference::Vulkan);
        let mut hybrid = moe_model();
        if let Some(meta) = hybrid.metadata.as_mut() {
            meta.full_attention_interval = Some(4);
        }
        let spec =
            backend.build_launch_spec(&hybrid, &LoadPreset::default(), 1, 64 * GIB, 64 * GIB);
        assert!(has_pair(&spec.args, "--ctx-checkpoints", "64"));
        assert!(spec.notes.contains(&LaunchNote::MoreCacheCheckpoints));

        let own = LoadPreset {
            extra_args: vec!["--ctx-checkpoints=8".into()],
            ..Default::default()
        };
        let spec = backend.build_launch_spec(&hybrid, &own, 1, 64 * GIB, 64 * GIB);
        assert_eq!(
            spec.args
                .iter()
                .filter(|a| a.starts_with("--ctx-checkpoints"))
                .count(),
            1
        );

        let plain = moe_model();
        let spec = backend.build_launch_spec(&plain, &LoadPreset::default(), 1, 64 * GIB, 64 * GIB);
        assert!(!spec.args.iter().any(|a| a == "--ctx-checkpoints"));
    }

    #[test]
    fn fresh_gpu_probe_cannot_expand_an_admitted_moe_plan() {
        use crate::manager::launch_vram;
        let backend = LlamaServerBackend::new(BackendPreference::Vulkan);
        let plan = |vram| {
            backend
                .build_launch_spec(&moe_model(), &LoadPreset::default(), 49152, vram, 48 * GIB)
                .moe_plan
                .unwrap()
        };
        assert!(!plan(launch_vram(80 * GIB, None)).action.is_offloading());
        assert!(
            plan(launch_vram(80 * GIB, Some(16 * GIB)))
                .action
                .is_offloading()
        );
        assert_eq!(launch_vram(12 * GIB, Some(16 * GIB)), 12 * GIB);
    }

    #[test]
    fn auto_wires_moe_offload_and_cache_for_oversized_moe() {
        use enif_core::{MoeDirectIoMode, MoeOffloadMode};

        let gib = GIB;
        let model = moe_model();
        let backend = LlamaServerBackend::new(BackendPreference::Vulkan);
        let auto_spec =
            backend.build_launch_spec(&model, &LoadPreset::default(), 49152, 16 * gib, 48 * gib);
        assert!(auto_spec.args.contains(&"-ncmoe".to_string()));
        assert!(!auto_spec.args.contains(&"--moe-cache-mib".to_string()));
        assert!(auto_spec.env.is_empty());

        // When host experts exceed RAM (NVMe streaming), auto switches to `-cmoe` + conservative VRAM cache.
        let nvme_spec =
            backend.build_launch_spec(&model, &LoadPreset::default(), 49152, 16 * gib, 12 * gib);
        assert!(nvme_spec.args.contains(&"-cmoe".to_string()));
        assert!(nvme_spec.args.contains(&"--moe-cache-mib".to_string()));

        let explicit = LoadPreset {
            moe_offload: MoeOffloadMode::FirstNLayers,
            moe_cpu_layers: Some(24),
            moe_cache_mib: Some(4096),
            moe_cache_cpu_share: Some(0.25),
            moe_direct_io: MoeDirectIoMode::ForceOn,
            ..Default::default()
        };
        let explicit_spec = backend.build_launch_spec(&model, &explicit, 49152, 16 * gib, 48 * gib);
        assert!(explicit_spec.args.windows(2).any(|w| w == ["-ncmoe", "24"]));
        assert!(
            explicit_spec
                .args
                .windows(2)
                .any(|w| w == ["--moe-cache-mib", "4096"])
        );
        assert!(
            explicit_spec
                .args
                .windows(2)
                .any(|w| w == ["--moe-cache-cpu-share", "0.25"])
        );
        assert!(
            explicit_spec
                .env
                .contains(&("LLAMA_MOE_CACHE_DIRECT_IO".to_string(), "1".to_string()))
        );
    }

    fn moe_model() -> LocalModel {
        use enif_core::GgufMetadata;

        let gib = GIB;
        LocalModel {
            id: "unsloth/Qwen4-35B-A3B-UD-IQ1_S".into(),
            display_name: "Qwen4-35B-A3B".into(),
            path: PathBuf::from("models/qwen4.gguf"),
            shard_paths: vec![PathBuf::from("models/qwen4.gguf")],
            total_bytes: 20 * gib,
            modified_at: None,
            quant: Some("IQ1_S".into()),
            metadata: Some(GgufMetadata {
                version: 3,
                tensor_count: 911,
                kv_count: 70,
                architecture: Some("qwen4exp".into()),
                name: Some("Qwen4-35B-A3B".into()),
                author: None,
                file_type: Some(24),
                quant_label: Some("IQ1_S".into()),
                block_count: Some(41),
                context_length: Some(1_048_576),
                embedding_length: Some(2048),
                attention_head_count: Some(16),
                attention_head_count_kv: Some(2),
                feed_forward_length: None,
                attention_key_length: Some(256),
                attention_value_length: Some(256),
                expert_count: Some(256),
                expert_used_count: Some(8),
                expert_feed_forward_length: Some(512),
                expert_shared_feed_forward_length: Some(512),
                leading_dense_block_count: None,
                vocab_size: Some(248_000),
                parameter_count: Some(35_000_000_000),
                is_embedding_model: false,
                is_rerank_model: false,
                supports_vision: false,
                has_chat_template: true,
                split_count: Some(2),
                split_index: Some(0),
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
            }),
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: None,
            engine: enif_core::ModelEngine::LlamaCpp,
            sd_components: None,
            onnx: None,
        }
    }

    #[test]
    fn moe_pin_respects_runtime_capabilities_and_saved_profiles() {
        let model = moe_model();
        let dir = std::env::temp_dir().join(format!("enif-moe-pin-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let preset = LoadPreset {
            moe_offload: enif_core::MoeOffloadMode::AllCpu,
            moe_pin_mib: Some(4096),
            moe_pin_warmup: Some(128),
            ..Default::default()
        };

        // 1. Official binary without moe_pin capability: never passes fork flags, emits note.
        let official =
            LlamaServerBackend::new(BackendPreference::Vulkan).with_expert_stats_dir(dir.clone());
        let spec = official.build_launch_spec(&model, &preset, 49152, 16 * GIB, 48 * GIB);
        assert!(!spec.args.iter().any(|a| a == "--moe-pin-mib"));
        assert!(!spec.args.iter().any(|a| a == "--moe-expert-stats"));
        assert!(spec.notes.contains(&LaunchNote::MoePinUnsupported));

        // 2. Enif fork binary, no saved profile yet: online warmup + records stats for next load.
        let fork = LlamaServerBackend::new(BackendPreference::Vulkan)
            .with_capabilities(RuntimeCapabilities { moe_pin: true })
            .with_expert_stats_dir(dir.clone());
        let warmup_spec = fork.build_launch_spec(&model, &preset, 49152, 16 * GIB, 48 * GIB);
        assert!(
            warmup_spec
                .args
                .windows(2)
                .any(|w| w == ["--moe-pin-mib", "4096"])
        );
        assert!(
            warmup_spec
                .args
                .windows(2)
                .any(|w| w == ["--moe-pin-warmup", "128"])
        );
        assert!(warmup_spec.args.iter().any(|a| a == "--moe-expert-stats"));
        assert!(!warmup_spec.args.iter().any(|a| a == "--moe-pin"));
        assert!(warmup_spec.notes.contains(&LaunchNote::MoePinWarmup));

        // 3. Saved profile exists: preloads with `--moe-pin <file>` and drops warmup note.
        let stats_file = expert_stats_path(&dir, &model.id);
        std::fs::write(&stats_file, "# llama-moe-expert-stats v1\n0 0 42\n").unwrap();
        let saved_spec = fork.build_launch_spec(&model, &preset, 49152, 16 * GIB, 48 * GIB);
        let expected_path = stats_file.to_string_lossy().to_string();
        assert!(
            saved_spec
                .args
                .windows(2)
                .any(|w| w == ["--moe-pin", expected_path.as_str()])
        );
        assert!(!saved_spec.notes.contains(&LaunchNote::MoePinWarmup));

        // 4. Apple Silicon Metal adds `--no-repack` when MoE cache or pinning is active so ARM64
        // `CPU_REPACK` does not silently disable the GPU MoE cache / pinning.
        let metal = LlamaServerBackend::new(BackendPreference::Metal)
            .with_capabilities(RuntimeCapabilities { moe_pin: true })
            .with_expert_stats_dir(dir.clone());
        let metal_spec = metal.build_launch_spec(&model, &preset, 49152, 24 * GIB, 32 * GIB);
        assert!(metal_spec.args.iter().any(|a| a == "--no-repack"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn embedding_and_rerank_models_raise_ubatch_to_batch_size() {
        let backend = LlamaServerBackend::new(BackendPreference::Vulkan);
        let preset = LoadPreset {
            batch_size: 2048,
            ubatch_size: 512,
            ..LoadPreset::default()
        };

        let mut embed_model = moe_model();
        embed_model.id = "nomic-embed-text-v1.5".into();
        embed_model.metadata.as_mut().unwrap().is_embedding_model = true;
        let embed_spec =
            backend.build_launch_spec(&embed_model, &preset, 49152, 16 * GIB, 32 * GIB);
        assert!(embed_spec.args.iter().any(|a| a == "--embeddings"));
        assert!(!embed_spec.args.iter().any(|a| a == "--reranking"));
        assert!(embed_spec.args.windows(2).any(|w| w == ["-ub", "2048"]));

        let mut rerank_model = moe_model();
        rerank_model.id = "bge-reranker-v2-m3".into();
        rerank_model.metadata.as_mut().unwrap().is_rerank_model = true;
        let rerank_spec =
            backend.build_launch_spec(&rerank_model, &preset, 49152, 16 * GIB, 32 * GIB);
        assert!(rerank_spec.args.iter().any(|a| a == "--reranking"));
        assert!(!rerank_spec.args.iter().any(|a| a == "--embeddings"));
        assert!(rerank_spec.args.windows(2).any(|w| w == ["-ub", "2048"]));
    }

    #[test]
    fn builds_whisper_and_sd_server_cli_args() {
        let mut whisper = moe_model();
        whisper.id = "ggml-large-v3-turbo".into();
        whisper.path = PathBuf::from("models/ggml-large-v3-turbo.bin");
        whisper.engine = enif_core::ModelEngine::WhisperCpp;
        let w_preset = LoadPreset {
            whisper_language: Some("en".into()),
            flash_attention: true,
            ..LoadPreset::default()
        };
        let w_spec = WhisperServerBackend::new(BackendPreference::Cuda).build_launch_spec(
            &whisper,
            &w_preset,
            49153,
            16 * GIB,
            32 * GIB,
        );
        assert_eq!(w_spec.health_path, "/health");
        assert!(w_spec.args.windows(2).any(|w| w == ["-l", "en"]));
        assert!(w_spec.args.iter().any(|a| a == "--convert"));
        assert!(w_spec.args.iter().any(|a| a == "-fa"));

        let mut sd = moe_model();
        sd.id = "flux1-schnell-Q4_K_S".into();
        sd.path = PathBuf::from("models/flux1-schnell-Q4_K_S.gguf");
        sd.engine = enif_core::ModelEngine::StableDiffusionCpp;
        sd.sd_components = Some(enif_core::SdModelComponents {
            vae_path: Some(PathBuf::from("models/ae.safetensors")),
            clip_l_path: Some(PathBuf::from("models/clip_l.safetensors")),
            t5xxl_path: Some(PathBuf::from("models/t5xxl_fp8.safetensors")),
            ..Default::default()
        });
        let sd_preset = LoadPreset {
            sd_offload_to_cpu: true,
            sd_vae_tiling: true,
            sd_steps: Some(4),
            sd_cfg_scale: Some(1.0),
            ..LoadPreset::default()
        };
        let sd_spec = SdServerBackend::new(BackendPreference::Vulkan).build_launch_spec(
            &sd,
            &sd_preset,
            49154,
            16 * GIB,
            32 * GIB,
        );
        assert_eq!(sd_spec.health_path, "/v1/models");
        assert!(
            sd_spec
                .args
                .windows(2)
                .any(|w| w == ["--diffusion-model", "models/flux1-schnell-Q4_K_S.gguf"])
        );
        assert!(sd_spec.args.iter().any(|a| a == "--offload-to-cpu"));
        assert!(sd_spec.args.iter().any(|a| a == "--vae-tiling"));
        assert!(sd_spec.args.windows(2).any(|w| w == ["--steps", "4"]));
    }

    #[test]
    fn builds_onnx_launch_args_for_cpu_and_gpu_families() {
        let lib = PathBuf::from("runtime/onnx/cuda/v1.32.0/lib/onnxruntime.dll");
        let make_onnx = |family: enif_core::OnnxFamily| {
            let mut m = moe_model();
            m.id = format!("test/{}", family.label());
            m.path = PathBuf::from("models/model.onnx");
            m.engine = enif_core::ModelEngine::Onnx;
            m.onnx = Some(enif_core::OnnxSpeechModel {
                family,
                task: family.task(),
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
            m
        };

        let preset = LoadPreset::default();
        // TinyVoca always stays on CPU even on a CUDA runtime.
        let tiny = make_onnx(enif_core::OnnxFamily::TinyVocaEnglish);
        let tiny_spec = OnnxBackend::new(BackendPreference::Cuda, lib.clone()).build_launch_spec(
            &tiny,
            &preset,
            49155,
            16 * GIB,
            32 * GIB,
        );
        assert!(tiny_spec.args.windows(2).any(|w| w == ["--device", "cpu"]));
        assert!(
            tiny_spec
                .args
                .windows(2)
                .any(|w| w == ["--ort-lib", lib.to_str().unwrap()])
        );

        // Kokoro uses CUDA on a CUDA runtime and CoreML on Metal, unless preset forces CPU.
        let kokoro = make_onnx(enif_core::OnnxFamily::Kokoro);
        let cuda_spec = OnnxBackend::new(BackendPreference::Cuda, lib.clone()).build_launch_spec(
            &kokoro,
            &preset,
            49156,
            16 * GIB,
            32 * GIB,
        );
        assert!(cuda_spec.args.windows(2).any(|w| w == ["--device", "cuda"]));

        let metal_spec = OnnxBackend::new(BackendPreference::Metal, lib.clone()).build_launch_spec(
            &kokoro,
            &preset,
            49157,
            16 * GIB,
            32 * GIB,
        );
        assert!(
            metal_spec
                .args
                .windows(2)
                .any(|w| w == ["--device", "coreml"])
        );

        let cpu_forced = LoadPreset {
            gpu_layers: Some(0),
            ..LoadPreset::default()
        };
        let forced_spec = OnnxBackend::new(BackendPreference::Cuda, lib.clone()).build_launch_spec(
            &kokoro,
            &cpu_forced,
            49158,
            16 * GIB,
            32 * GIB,
        );
        assert!(
            forced_spec
                .args
                .windows(2)
                .any(|w| w == ["--device", "cpu"])
        );

        let cpu_rt_spec = OnnxBackend::new(BackendPreference::Cpu, lib).build_launch_spec(
            &kokoro,
            &preset,
            49159,
            16 * GIB,
            32 * GIB,
        );
        assert!(
            cpu_rt_spec
                .args
                .windows(2)
                .any(|w| w == ["--device", "cpu"])
        );
    }

    #[test]
    fn onnx_vulkan_maps_to_directml_on_windows() {
        let lib = PathBuf::from("runtime/onnx/directml/lib/onnxruntime.dll");
        let mut kokoro = moe_model();
        kokoro.id = "test/kokoro".into();
        kokoro.path = PathBuf::from("models/model.onnx");
        kokoro.engine = enif_core::ModelEngine::Onnx;
        kokoro.onnx = Some(enif_core::OnnxSpeechModel {
            family: enif_core::OnnxFamily::Kokoro,
            task: enif_core::OnnxFamily::Kokoro.task(),
            voices: vec!["af_heart".into()],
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
        let backend = OnnxBackend::new(BackendPreference::Vulkan, lib);
        let expected = if cfg!(target_os = "windows") {
            "directml"
        } else {
            "cpu"
        };
        assert_eq!(
            backend.resolved_device(&kokoro, &LoadPreset::default()),
            expected
        );
    }

    #[test]
    fn mlx_backend_wires_new_flags_notes_env_and_distributed_forwarding() {
        let mut model = LocalModel {
            id: "mlx-community/Qwen2.5-VL-7B-4bit".into(),
            display_name: "Qwen2.5-VL-7B-4bit".into(),
            path: PathBuf::from("models/Qwen2.5-VL-7B-4bit"),
            shard_paths: vec![PathBuf::from("models/Qwen2.5-VL-7B-4bit/model.safetensors")],
            total_bytes: 5 * GIB,
            modified_at: None,
            quant: Some("MLX-4bit".into()),
            metadata: Some(enif_core::GgufMetadata {
                version: 0,
                tensor_count: 0,
                kv_count: 0,
                architecture: Some("qwen2_5_vl".into()),
                name: Some("Qwen2.5-VL-7B-4bit".into()),
                author: None,
                file_type: None,
                quant_label: Some("MLX-4bit".into()),
                block_count: Some(28),
                context_length: Some(32768),
                embedding_length: Some(3584),
                attention_head_count: Some(28),
                attention_head_count_kv: Some(4),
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
                is_embedding_model: false,
                is_rerank_model: false,
                supports_vision: true,
                has_chat_template: true,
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
            }),
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: Some("mlx-community/Qwen2.5-VL-7B-4bit".into()),
            engine: enif_core::ModelEngine::Mlx,
            sd_components: None,
            onnx: None,
        };
        let py = PathBuf::from("/opt/enif/tools/mlx-convert/.venv/bin/python");
        let launcher = PathBuf::from("/opt/enif/tools/mlx-convert/enif_mlx_server.py");
        let backend = MlxServerBackend::new(BackendPreference::Metal, Some(py), Some(launcher));

        let full_preset = LoadPreset {
            mlx_kv_bits: Some(4),
            mlx_kv_group_size: Some(64),
            mlx_cache_limit_mib: None,
            mlx_adapter_path: Some(PathBuf::from("/adapters/lora")),
            mlx_draft_model: Some(PathBuf::from("/models/draft")),
            spec_draft_max: Some(6),
            mlx_prompt_cache_size: Some(8),
            mlx_prompt_cache_bytes_mib: Some(256),
            mlx_trust_remote_code: true,
            mlx_chat_template: Some("{% for m in messages %}{% endfor %}".into()),
            temperature: Some(0.6),
            top_p: Some(0.9),
            top_k: Some(40),
            min_p: Some(0.05),
            extra_args: vec![
                "--host".into(),
                "0.0.0.0".into(),
                "--port=9999".into(),
                "--model".into(),
                "/evil".into(),
                "--max-tokens".into(),
                "4096".into(),
            ],
            ..LoadPreset::default()
        };
        let spec = backend.build_launch_spec(&model, &full_preset, 8095, 32 * GIB, 32 * GIB);
        assert!(has_pair(&spec.args, "--kv-bits", "4"));
        assert!(has_pair(&spec.args, "--kv-group-size", "64"));
        assert!(has_pair(&spec.args, "--adapter-path", "/adapters/lora"));
        assert!(has_pair(&spec.args, "--draft-model", "/models/draft"));
        assert!(has_pair(&spec.args, "--num-draft-tokens", "6"));
        assert!(has_pair(&spec.args, "--prompt-cache-size", "8"));
        assert!(has_pair(
            &spec.args,
            "--prompt-cache-bytes",
            &(256u64 * 1024 * 1024).to_string()
        ));
        assert!(spec.args.contains(&"--trust-remote-code".to_string()));
        assert!(has_pair(
            &spec.args,
            "--chat-template",
            "{% for m in messages %}{% endfor %}"
        ));
        assert!(has_pair(&spec.args, "--temp", "0.6"));
        assert!(has_pair(&spec.args, "--top-p", "0.9"));
        assert!(has_pair(&spec.args, "--top-k", "40"));
        assert!(has_pair(&spec.args, "--min-p", "0.05"));
        assert!(has_pair(&spec.args, "--max-tokens", "4096"));
        assert!(!spec.args.contains(&"0.0.0.0".to_string()));
        assert!(!spec.args.iter().any(|a| a == "--port=9999"));
        assert!(!spec.args.contains(&"/evil".to_string()));
        assert!(spec.notes.contains(&LaunchNote::MlxKvQuantDisablesBatching));
        assert!(
            spec.env
                .contains(&("HF_HUB_OFFLINE".to_string(), "1".to_string()))
        );
        assert!(
            !spec
                .env
                .iter()
                .any(|(k, _)| k == "ENIF_MLX_CACHE_LIMIT_BYTES"),
            "Auto cache limit must omit ENIF_MLX_CACHE_LIMIT_BYTES"
        );
        assert!(
            spec.env
                .contains(&("ENIF_MLX_VLM".to_string(), "1".to_string()))
        );

        // Distributed mode forwards --env and skips --adapter-path / --draft-model.
        let dist_preset = LoadPreset {
            mlx_cache_limit_mib: Some(2048),
            mlx_distributed: Some(enif_core::MlxDistributedConfig {
                enabled: true,
                backend: enif_core::MlxDistributedBackend::Ring,
                strategy: MlxParallelStrategy::Tensor,
                hosts: vec!["10.0.0.1".into(), "10.0.0.2".into()],
                hostfile: None,
            }),
            ..full_preset
        };
        let dist = backend.build_launch_spec(&model, &dist_preset, 8096, 32 * GIB, 32 * GIB);
        assert!(has_pair(&dist.args, "--env", "HF_HUB_OFFLINE=1"));
        assert!(has_pair(
            &dist.args,
            "--env",
            &format!("ENIF_MLX_CACHE_LIMIT_BYTES={}", 2048u64 * 1024 * 1024)
        ));
        assert!(has_pair(&dist.args, "--env", "ENIF_MLX_VLM=1"));
        assert!(!dist.args.contains(&"--adapter-path".to_string()));
        assert!(!dist.args.contains(&"--draft-model".to_string()));
        assert!(!dist.args.contains(&"--num-draft-tokens".to_string()));

        // Non-VLM model omits ENIF_MLX_VLM.
        model.metadata.as_mut().unwrap().supports_vision = false;
        let text_spec =
            backend.build_launch_spec(&model, &LoadPreset::default(), 8097, 32 * GIB, 32 * GIB);
        assert!(!text_spec.env.iter().any(|(k, _)| k == "ENIF_MLX_VLM"));
        assert!(text_spec.notes.is_empty());
    }

    #[test]
    fn mlx_backend_single_node_and_distributed_specs() {
        let model = LocalModel {
            id: "mlx-community/Qwen3-8B-4bit".into(),
            display_name: "Qwen3-8B-4bit".into(),
            path: PathBuf::from("models/Qwen3-8B-4bit"),
            shard_paths: vec![PathBuf::from("models/Qwen3-8B-4bit/model.safetensors")],
            total_bytes: 5 * GIB,
            modified_at: None,
            quant: Some("MLX-4bit".into()),
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: Some("mlx-community/Qwen3-8B-4bit".into()),
            engine: enif_core::ModelEngine::Mlx,
            sd_components: None,
            onnx: None,
        };
        let py = PathBuf::from("/opt/enif/tools/mlx-convert/.venv/bin/python");
        let launcher = PathBuf::from("/opt/enif/tools/mlx-convert/enif_mlx_server.py");
        let backend = MlxServerBackend::new(
            BackendPreference::Metal,
            Some(py.clone()),
            Some(launcher.clone()),
        );

        let single_preset = LoadPreset {
            mlx_kv_bits: Some(4),
            mlx_cache_limit_mib: Some(1024),
            ..LoadPreset::default()
        };
        let spec = backend.build_launch_spec(&model, &single_preset, 8091, 32 * GIB, 32 * GIB);
        assert_eq!(spec.health_path, "/health");
        assert!(spec.executable_override.is_none());
        assert_eq!(spec.args[0], launcher.to_string_lossy());
        assert!(spec.args.windows(2).any(|w| w == ["--kv-bits", "4"]));
        assert!(
            spec.args
                .windows(2)
                .any(|w| w == ["--quantized-kv-start", "0"]),
            "mlx_lm.server would keep the first 5000 tokens unquantized"
        );
        assert!(spec.args.windows(2).any(|w| w == ["--port", "8091"]));
        assert!(!spec.args.contains(&"--pipeline".to_string()));
        let unquantized = LoadPreset::default();
        let plain = backend.build_launch_spec(&model, &unquantized, 8091, 32 * GIB, 32 * GIB);
        assert!(!plain.args.iter().any(|a| a == "--quantized-kv-start"));
        // Without Enif's launcher nothing protects sliding-window caches, so keep the default.
        let bare = MlxServerBackend::new(BackendPreference::Metal, Some(py.clone()), None)
            .build_launch_spec(&model, &single_preset, 8091, 32 * GIB, 32 * GIB);
        assert!(!bare.args.iter().any(|a| a == "--quantized-kv-start"));

        // Architectures that fail on a quantized cache run without the setting.
        let dir = std::env::temp_dir().join(format!("enif-mlx-mla-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        for (config, quantized) in [
            (r#"{"model_type":"qwen3"}"#, true),
            (r#"{"model_type":"deepseek_v3","kv_lora_rank":512}"#, false),
            (
                r#"{"model_type":"kimi_vl","text_config":{"kv_lora_rank":512}}"#,
                false,
            ),
            (r#"{"model_type":"plamo2"}"#, false),
        ] {
            std::fs::write(dir.join("config.json"), config).unwrap();
            let local = LocalModel {
                path: dir.clone(),
                ..model.clone()
            };
            let spec = backend.build_launch_spec(&local, &single_preset, 8091, GIB, GIB);
            assert_eq!(
                spec.args.iter().any(|a| a == "--kv-bits"),
                quantized,
                "{config}"
            );
            assert_eq!(spec.notes.is_empty(), !quantized, "{config}");
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            spec.env
                .contains(&("HF_HUB_OFFLINE".to_string(), "1".to_string()))
        );
        assert!(spec.env.contains(&(
            "ENIF_MLX_CACHE_LIMIT_BYTES".to_string(),
            (1024u64 * 1024 * 1024).to_string()
        )));

        let ring_preset = LoadPreset {
            mlx_distributed: Some(enif_core::MlxDistributedConfig {
                enabled: true,
                backend: enif_core::MlxDistributedBackend::Ring,
                strategy: MlxParallelStrategy::Pipeline,
                hosts: vec!["10.0.0.1".into(), "10.0.0.2".into()],
                hostfile: None,
            }),
            ..LoadPreset::default()
        };
        let ring = backend.build_launch_spec(&model, &ring_preset, 8092, 32 * GIB, 32 * GIB);
        assert_eq!(
            ring.executable_override,
            Some(PathBuf::from(
                "/opt/enif/tools/mlx-convert/.venv/bin/mlx.launch"
            ))
        );
        assert!(ring.args.windows(2).any(|w| w == ["--backend", "ring"]));
        assert!(
            ring.args
                .windows(2)
                .any(|w| w == ["--hosts", "10.0.0.1,10.0.0.2"])
        );
        assert!(ring.args.contains(&"--".to_string()));
        assert!(ring.args.contains(&py.to_string_lossy().to_string()));
        assert!(ring.args.contains(&"--pipeline".to_string()));

        let jaccl_preset = LoadPreset {
            mlx_distributed: Some(enif_core::MlxDistributedConfig {
                enabled: true,
                backend: enif_core::MlxDistributedBackend::Jaccl,
                strategy: MlxParallelStrategy::Tensor,
                hosts: Vec::new(),
                hostfile: Some(PathBuf::from("/etc/enif/jaccl.json")),
            }),
            ..LoadPreset::default()
        };
        let jaccl = backend.build_launch_spec(&model, &jaccl_preset, 8093, 32 * GIB, 32 * GIB);
        assert!(jaccl.args.windows(2).any(|w| w == ["--backend", "jaccl"]));
        assert!(
            jaccl
                .args
                .windows(2)
                .any(|w| w == ["--hostfile", "/etc/enif/jaccl.json"])
        );
        assert!(!jaccl.args.contains(&"--pipeline".to_string()));

        // Leading-`-` and whitespace/control-char hosts and hostfiles are filtered out.
        let bad_dist_preset = LoadPreset {
            mlx_distributed: Some(enif_core::MlxDistributedConfig {
                enabled: true,
                backend: enif_core::MlxDistributedBackend::Ring,
                strategy: MlxParallelStrategy::Tensor,
                hosts: vec!["--evil".into(), "10.0.0.1".into(), "10.0.0.2 bad".into()],
                hostfile: Some(PathBuf::from("-flag.json")),
            }),
            ..LoadPreset::default()
        };
        let filtered =
            backend.build_launch_spec(&model, &bad_dist_preset, 8094, 32 * GIB, 32 * GIB);
        assert!(filtered.executable_override.is_none());
        assert!(
            !filtered
                .args
                .iter()
                .any(|a| a == "--evil" || a == "-flag.json")
        );
    }

    #[test]
    fn rpc_servers_are_validated_and_joined() {
        let backend = LlamaServerBackend::new(BackendPreference::Cuda);
        let model = moe_model();
        let preset = LoadPreset {
            rpc_servers: vec![
                " 10.0.0.2:50052 ".into(),
                "".into(),
                "   ".into(),
                "--evil".into(),
                "-h".into(),
                "10.0.0.3:50052 --inject".into(),
                "10.0.0.4:50052\nfoo".into(),
                "10.0.0.5:50052\0".into(),
                "gpu-2.local:50052".into(),
            ],
            ..LoadPreset::default()
        };
        let spec = backend.build_launch_spec(&model, &preset, 8080, 16 * GIB, 32 * GIB);
        assert!(has_pair(
            &spec.args,
            "--rpc",
            "10.0.0.2:50052,gpu-2.local:50052"
        ));

        let all_invalid = LoadPreset {
            rpc_servers: vec!["--flag".into(), "bad host:50052".into(), "  ".into()],
            ..LoadPreset::default()
        };
        let spec = backend.build_launch_spec(&model, &all_invalid, 8080, 16 * GIB, 32 * GIB);
        assert!(!spec.args.iter().any(|a| a == "--rpc"));

        let extra_override = LoadPreset {
            rpc_servers: vec!["10.0.0.2:50052".into()],
            extra_args: vec!["--rpc=10.0.0.9:50052".into()],
            ..LoadPreset::default()
        };
        let spec = backend.build_launch_spec(&model, &extra_override, 8080, 16 * GIB, 32 * GIB);
        assert_eq!(
            spec.args.iter().filter(|a| a.starts_with("--rpc")).count(),
            1
        );
    }
}
