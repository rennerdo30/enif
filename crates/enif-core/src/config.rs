use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Failed to parse config TOML: {0}")]
    TomlDe(#[from] toml::de::Error),
    #[error("Failed to serialize config TOML: {0}")]
    TomlSer(#[from] toml::ser::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum BackendPreference {
    #[default]
    Auto,
    Cuda,
    Vulkan,
    Rocm,
    Metal,
    Cpu,
}

impl BackendPreference {
    pub const ALL: [Self; 6] = [
        Self::Auto,
        Self::Cuda,
        Self::Vulkan,
        Self::Rocm,
        Self::Metal,
        Self::Cpu,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto-detect",
            Self::Cuda => "NVIDIA CUDA",
            Self::Vulkan => "Vulkan (AMD / Intel / NVIDIA)",
            Self::Rocm => "AMD ROCm / HIP",
            Self::Metal => "Apple Metal",
            Self::Cpu => "CPU Only",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
            Self::Rocm => "rocm",
            Self::Metal => "metal",
            Self::Cpu => "cpu",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheQuant {
    #[default]
    F16,
    Q8_0,
    Q4_0,
}

impl KvCacheQuant {
    pub const ALL: [Self; 3] = [Self::F16, Self::Q8_0, Self::Q4_0];

    pub fn cli_value(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    pub fn bytes_per_element(self) -> f64 {
        match self {
            Self::F16 => 2.0,
            Self::Q8_0 => 1.0625,
            Self::Q4_0 => 0.5625,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum RopeScaling {
    #[default]
    None,
    Linear,
    Yarn,
}

impl RopeScaling {
    pub const ALL: [Self; 3] = [Self::None, Self::Linear, Self::Yarn];

    pub fn cli_value(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Linear => Some("linear"),
            Self::Yarn => Some("yarn"),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "Default (Model)",
            Self::Linear => "Linear",
            Self::Yarn => "YaRN",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SplitMode {
    #[default]
    Layer,
    Row,
    None,
}

impl SplitMode {
    pub const ALL: [Self; 3] = [Self::Layer, Self::Row, Self::None];

    pub fn cli_value(self) -> &'static str {
        match self {
            Self::Layer => "layer",
            Self::Row => "row",
            Self::None => "none",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Layer => "Layer split",
            Self::Row => "Row split",
            Self::None => "Single GPU",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MoeOffloadMode {
    /// Automatically offload MoE routed experts to host + size VRAM LRU cache when an MoE model exceeds VRAM.
    #[default]
    Auto,
    /// Disable MoE-specific expert offloading (keep experts with their layer assignment).
    Off,
    /// Keep all routed MoE expert weights in host RAM/disk (`-cmoe`).
    AllCpu,
    /// Keep the first `moe_cpu_layers` layers' MoE expert weights in host RAM/disk (`-ncmoe N`).
    FirstNLayers,
}

impl MoeOffloadMode {
    pub const ALL: [Self; 4] = [Self::Auto, Self::Off, Self::AllCpu, Self::FirstNLayers];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Off => "Off",
            Self::AllCpu => "All CPU (-cmoe)",
            Self::FirstNLayers => "First N (-ncmoe)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Off => "Off",
            Self::AllCpu => "All CPU",
            Self::FirstNLayers => "First N",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MoeDirectIoMode {
    /// Let llama.cpp switch to Direct I/O automatically when host-mapped experts exceed ~1.2x free RAM.
    #[default]
    Auto,
    /// Force `LLAMA_MOE_CACHE_DIRECT_IO=1` (NVMe Direct I/O streaming).
    ForceOn,
    /// Force `LLAMA_MOE_CACHE_DIRECT_IO=0` (standard OS mmap).
    ForceOff,
}

impl MoeDirectIoMode {
    pub const ALL: [Self; 3] = [Self::Auto, Self::ForceOn, Self::ForceOff];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::ForceOn => "Force On",
            Self::ForceOff => "Force Off",
        }
    }

    pub fn env_value(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::ForceOn => Some("1"),
            Self::ForceOff => Some("0"),
        }
    }
}

/// Distributed communication backend for `mlx.launch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MlxDistributedBackend {
    #[default]
    Auto,
    Ring,
    Jaccl,
    JacclRing,
    Mpi,
}

impl MlxDistributedBackend {
    pub fn cli_value(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::Ring => Some("ring"),
            Self::Jaccl => Some("jaccl"),
            Self::JacclRing => Some("jaccl-ring"),
            Self::Mpi => Some("mpi"),
        }
    }
}

/// Parallelism strategy for distributed `mlx_lm.server` launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MlxParallelStrategy {
    #[default]
    Pipeline,
    Tensor,
}

/// Multi-node MLX distributed serving configuration (`mlx.launch`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MlxDistributedConfig {
    pub enabled: bool,
    pub backend: MlxDistributedBackend,
    pub strategy: MlxParallelStrategy,
    pub hosts: Vec<String>,
    pub hostfile: Option<PathBuf>,
}

/// Speculative decoding policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeculativeMode {
    #[default]
    Off,
    /// Use multi-token prediction when available: an `mtp-*.gguf` draft next to the model, or
    /// MTP heads inside the model file. Runs with a single slot (`-np 1`).
    Mtp,
}

/// Slots llama.cpp uses when `-np` is left to it (for planning).
pub const AUTO_PARALLEL_SLOTS: u32 = 4;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoadPreset {
    /// `None` = auto/offload all layers (`-ngl 999`). `Some(0)` = CPU only.
    pub gpu_layers: Option<u32>,
    /// Optional CUDA device UUID. None lets the scheduler choose.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cuda_device: Option<String>,
    /// Context length (`-c`).
    pub context_length: u32,
    /// Enable Flash Attention (`-fa on`).
    pub flash_attention: bool,
    /// KV cache K quantization (`--cache-type-k`).
    pub kv_cache_k: KvCacheQuant,
    /// KV cache V quantization (`--cache-type-v`).
    pub kv_cache_v: KvCacheQuant,
    /// Logical batch size (`-b`).
    pub batch_size: u32,
    /// Physical micro-batch size (`-ub`).
    pub ubatch_size: u32,
    /// CPU threads (`-t`); `None` lets runtime pick physical cores.
    pub threads: Option<u32>,
    /// Use memory-mapped model loading (`--mmap` / `--no-mmap`).
    pub mmap: bool,
    /// Lock model in RAM (`--mlock`).
    pub mlock: bool,
    /// RoPE scaling mode (`--rope-scaling`).
    pub rope_scaling: RopeScaling,
    /// Optional RoPE frequency base (`--rope-freq-base`).
    pub rope_freq_base: Option<f32>,
    /// Optional RoPE frequency scale (`--rope-freq-scale`).
    pub rope_freq_scale: Option<f32>,
    /// Multi-GPU split mode (`--split-mode`).
    pub split_mode: SplitMode,
    /// Multi-GPU proportions, e.g. `"50,50"` (`--tensor-split`).
    pub tensor_split: Option<String>,
    /// Enable embedding extraction endpoint (`--embeddings`).
    pub embeddings: bool,
    /// Enable reranking endpoint (`--reranking`, attaches rank pooling head).
    pub reranking: bool,
    /// Keep this model pinned in VRAM: never evicted by LRU swapping or idle TTL.
    pub keep_loaded: bool,
    /// Load this model automatically when the Enif server starts up.
    pub load_on_startup: bool,
    /// Default spoken language for `whisper-server` (e.g. `"auto"`, `"en"`, `"de"`, `"ja"`).
    pub whisper_language: Option<String>,
    /// Offload Stable Diffusion text encoders / weights to CPU RAM (`--offload-to-cpu`).
    pub sd_offload_to_cpu: bool,
    /// Enable VAE tiling in `sd-server` (`--vae-tiling`) to lower peak VRAM at high resolution.
    pub sd_vae_tiling: bool,
    /// Default sampling steps for `sd-server` (`--steps N`).
    pub sd_steps: Option<u32>,
    /// Default CFG scale for `sd-server` (`--cfg-scale F`).
    pub sd_cfg_scale: Option<f32>,
    /// Concurrent request slots inside `llama-server` (`-np`); `None` lets llama.cpp decide
    /// (it then also shares one KV cache between the slots).
    pub parallel_slots: Option<u32>,
    /// One KV cache shared by all slots (`--kv-unified`): each request can use the whole context.
    pub kv_unified: bool,
    /// Speculative decoding with multi-token prediction (`--spec-type draft-mtp`).
    pub speculative: SpeculativeMode,
    /// Tokens drafted per step (`--spec-draft-n-max`); `None` = llama.cpp default.
    pub spec_draft_max: Option<u32>,
    /// Default sampling (requests can still override these).
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repeat_penalty: Option<f32>,
    /// Warn when the context is set above this many tokens (known quality or speed problems of a
    /// model or llama.cpp build beyond a length).
    pub context_warning_above: Option<u32>,
    /// Reuse cached prompt chunks of at least this many tokens even after earlier text changed
    /// (`--cache-reuse N`); `None` = off. Ignored for hybrid and sliding-window models, whose
    /// cache cannot be shifted.
    pub cache_reuse: Option<u32>,
    /// System RAM for saved prompt caches in MiB (`--cache-ram N`); `None` = llama.cpp default.
    pub prompt_cache_ram_mib: Option<u32>,
    /// Mixture-of-Experts routed expert offload policy (`-cmoe` / `-ncmoe`).
    pub moe_offload: MoeOffloadMode,
    /// Number of leading MoE layers to offload to host when `moe_offload == FirstNLayers` (`-ncmoe N`).
    pub moe_cpu_layers: Option<u32>,
    /// VRAM expert LRU cache budget in MiB (`--moe-cache-mib N`).
    /// `None` auto-sizes from available VRAM headroom when offloading; `Some(0)` disables caching.
    pub moe_cache_mib: Option<u32>,
    /// Fraction (`0.0..=1.0`) of MoE cache misses evaluated on CPU (`--moe-cache-cpu-share F`).
    pub moe_cache_cpu_share: Option<f32>,
    /// NVMe Direct I/O policy for MoE cache misses (`LLAMA_MOE_CACHE_DIRECT_IO`).
    pub moe_direct_io: MoeDirectIoMode,
    /// VRAM budget in MiB for permanently pinned hot MoE experts (`--moe-pin-mib N`, Enif fork).
    /// Additive with `moe_cache_mib`; `None` or `Some(0)` disables pinning.
    pub moe_pin_mib: Option<u32>,
    /// Tokens observed (prefill + decode) before freezing online-learned pinned experts when no
    /// saved expert stats file exists yet (`--moe-pin-warmup N`, `None` = llama.cpp default 256).
    pub moe_pin_warmup: Option<u32>,
    /// Record per-layer MoE expert selection counts (`--moe-expert-stats <file>`, Enif fork) so
    /// future loads can preload hot experts immediately. Automatically active when `moe_pin_mib > 0`.
    pub moe_expert_stats: bool,
    /// MLX KV cache quantization bits (`--kv-bits` on `mlx_lm.server`, e.g. 2, 3, 4, 6, or 8).
    pub mlx_kv_bits: Option<u8>,
    /// MLX KV cache quantization group size (`--kv-group-size` on `mlx_lm.server`).
    pub mlx_kv_group_size: Option<u32>,
    /// MLX Metal buffer cache limit in MiB (`mx.set_cache_limit`).
    pub mlx_cache_limit_mib: Option<u32>,
    /// Optional LoRA adapter directory (`--adapter-path` on `mlx_lm.server`).
    pub mlx_adapter_path: Option<PathBuf>,
    /// Optional speculative decoding draft model directory (`--draft-model` on `mlx_lm.server`).
    pub mlx_draft_model: Option<PathBuf>,
    /// Maximum entries kept in MLX prompt cache (`--prompt-cache-size`).
    pub mlx_prompt_cache_size: Option<u32>,
    /// Maximum RAM/memory budget in MiB for MLX prompt cache (`--prompt-cache-bytes`).
    pub mlx_prompt_cache_bytes_mib: Option<u32>,
    /// Allow custom Python code when loading MLX tokenizers/models (`--trust-remote-code`).
    pub mlx_trust_remote_code: bool,
    /// Optional custom chat template override (`--chat-template` on `mlx_lm.server`).
    pub mlx_chat_template: Option<String>,
    /// Optional multi-node MLX distributed serving config (`mlx.launch`).
    pub mlx_distributed: Option<MlxDistributedConfig>,
    /// Remote RPC worker addresses for distributed `llama-server --rpc`.
    pub rpc_servers: Vec<String>,
    /// Optional total VRAM pool override in MiB for heterogeneous multi-pod `--rpc` or
    /// multi-Mac `mlx_distributed` setups. `None` infers homogeneous scaling across nodes.
    #[serde(default)]
    pub distributed_vram_mib: Option<u64>,
    /// Extra verbatim CLI arguments appended to `llama-server`.
    pub extra_args: Vec<String>,
}

impl LoadPreset {
    /// Slots llama-server runs with: one for speculative decoding, else the preset's or llama.cpp's.
    pub fn effective_parallel_slots(&self) -> u32 {
        if self.speculative != SpeculativeMode::Off {
            return 1;
        }
        self.parallel_slots.unwrap_or(AUTO_PARALLEL_SLOTS).max(1)
    }

    /// Requests the ONNX engine runs at once (one ONNX Runtime session set each).
    pub fn onnx_parallel(&self) -> u32 {
        self.parallel_slots.unwrap_or(ONNX_DEFAULT_PARALLEL).max(1)
    }

    /// CPU threads per ONNX request: the preset's, else a few (small models gain little from more).
    pub fn onnx_threads(&self, cpu_threads: u32) -> u32 {
        self.threads
            .unwrap_or_else(|| cpu_threads.clamp(1, ONNX_DEFAULT_THREADS))
            .max(1)
    }
}

/// Parallel requests of the ONNX engine without a preset value (voice calls speak one sentence at a time).
pub const ONNX_DEFAULT_PARALLEL: u32 = 2;
/// CPU threads per ONNX request without a preset value.
pub const ONNX_DEFAULT_THREADS: u32 = 4;

impl Default for LoadPreset {
    fn default() -> Self {
        Self {
            gpu_layers: None,
            cuda_device: None,
            context_length: 8192,
            flash_attention: true,
            kv_cache_k: KvCacheQuant::F16,
            kv_cache_v: KvCacheQuant::F16,
            batch_size: 2048,
            ubatch_size: 512,
            threads: None,
            mmap: true,
            mlock: false,
            rope_scaling: RopeScaling::None,
            rope_freq_base: None,
            rope_freq_scale: None,
            split_mode: SplitMode::Layer,
            tensor_split: None,
            embeddings: false,
            reranking: false,
            keep_loaded: false,
            load_on_startup: false,
            whisper_language: None,
            sd_offload_to_cpu: false,
            sd_vae_tiling: false,
            sd_steps: None,
            sd_cfg_scale: None,
            parallel_slots: None,
            kv_unified: false,
            speculative: SpeculativeMode::Off,
            spec_draft_max: None,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            repeat_penalty: None,
            context_warning_above: None,
            cache_reuse: None,
            prompt_cache_ram_mib: None,
            moe_offload: MoeOffloadMode::Auto,
            moe_cpu_layers: None,
            moe_cache_mib: None,
            moe_cache_cpu_share: None,
            moe_direct_io: MoeDirectIoMode::Auto,
            moe_pin_mib: None,
            moe_pin_warmup: None,
            moe_expert_stats: false,
            mlx_kv_bits: None,
            mlx_kv_group_size: None,
            mlx_cache_limit_mib: None,
            mlx_adapter_path: None,
            mlx_draft_model: None,
            mlx_prompt_cache_size: None,
            mlx_prompt_cache_bytes_mib: None,
            mlx_trust_remote_code: false,
            mlx_chat_template: None,
            mlx_distributed: None,
            rpc_servers: Vec::new(),
            distributed_vram_mib: None,
            extra_args: Vec::new(),
        }
    }
}

impl LoadPreset {
    /// One-line description of the settings a slot of `engine` runs with.
    pub fn summary(&self, engine: ModelEngine) -> String {
        let ngl = match self.gpu_layers {
            None => "GPU: All".to_string(),
            Some(0) => "CPU".to_string(),
            Some(n) => format!("GPU: {n}L"),
        };
        let fa = if self.flash_attention { "FA" } else { "no-FA" };
        let kv = if let Some(bits) = self.mlx_kv_bits.filter(|_| engine == ModelEngine::Mlx) {
            format!("KV:{bits}-bit")
        } else if self.kv_cache_k == self.kv_cache_v {
            format!("KV:{}", self.kv_cache_k.cli_value())
        } else {
            format!(
                "KV:{}/{}",
                self.kv_cache_k.cli_value(),
                self.kv_cache_v.cli_value()
            )
        };
        let moe = match self.moe_offload {
            MoeOffloadMode::AllCpu => match self.moe_cache_mib {
                Some(0) => " · MoE:CPU".to_string(),
                Some(mib) => format!(" · MoE:CPU+{mib}M"),
                None => " · MoE:CPU+auto".to_string(),
            },
            MoeOffloadMode::FirstNLayers => {
                let n = self.moe_cpu_layers.unwrap_or(0);
                match self.moe_cache_mib {
                    Some(0) => format!(" · MoE:{n}L"),
                    Some(mib) => format!(" · MoE:{n}L+{mib}M"),
                    None => format!(" · MoE:{n}L+auto"),
                }
            }
            MoeOffloadMode::Auto => match self.moe_cache_mib {
                Some(mib) if mib > 0 => format!(" · MoE-cache:{mib}M"),
                _ => String::new(),
            },
            MoeOffloadMode::Off => String::new(),
        };
        let pin = match self.moe_pin_mib {
            Some(mib) if mib > 0 => format!(" · MoE-pin:{mib}M"),
            _ => String::new(),
        };
        format!(
            "{ngl} · ctx {} · {fa} · {kv}{moe}{pin}",
            self.context_length
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub cors_enabled: bool,
    pub api_key: Option<String>,
    pub jit_load: bool,
    pub auto_recovery: bool,
    pub predictive_loading: bool,
    pub automatic_health_checks: bool,
    /// Unload models idle longer than this many seconds (`0` disables auto-unload).
    pub idle_ttl_secs: u64,
    pub max_loaded_models: usize,
    pub auto_start_server: bool,
    /// Only load a model next to others when its estimated VRAM fits the GPU budget;
    /// otherwise queue the request and swap models once in-flight requests drain.
    pub vram_aware_scheduling: bool,
    pub reserve_mib_per_gpu: u32,
    /// How long a request may wait in the model-swap queue before failing with 503.
    pub queue_timeout_secs: u64,
    /// Maximum number of requests waiting for a model swap; further requests get 429.
    pub max_queue_length: usize,
    /// Optional per-client queue limit (`None` defaults to half of `max_queue_length`; `Some(0)` disables).
    #[serde(default)]
    pub max_queue_per_client: Option<usize>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 1234,
            cors_enabled: true,
            api_key: None,
            jit_load: true,
            auto_recovery: true,
            predictive_loading: true,
            automatic_health_checks: true,
            idle_ttl_secs: 1800,
            max_loaded_models: 4,
            auto_start_server: true,
            vram_aware_scheduling: true,
            reserve_mib_per_gpu: 0,
            queue_timeout_secs: 300,
            max_queue_length: 128,
            max_queue_per_client: None,
        }
    }
}

impl ServerConfig {
    /// Address a client on this machine uses: wildcard binds become loopback, IPv6 is bracketed.
    pub fn base_url(&self) -> String {
        let host = self.host.trim().trim_matches(['[', ']']);
        let display_host = match host {
            "0.0.0.0" | "" => "127.0.0.1".to_string(),
            "::" => "[::1]".to_string(),
            h if h.contains(':') => format!("[{h}]"),
            h => h.to_string(),
        };
        format!("http://{display_host}:{}", self.port)
    }

    /// The settings to write to the config file. Values given on the `enif serve` command line
    /// (`applied`, replacing `file`) apply to that run only: a field that still holds its
    /// command-line value is saved with the file's value; a field changed since is saved as is.
    pub fn without_overrides(&self, applied: &ServerConfig, file: &ServerConfig) -> ServerConfig {
        fn keep<T: PartialEq + Clone>(current: &T, applied: &T, file: &T) -> T {
            if applied != file && current == applied {
                file.clone()
            } else {
                current.clone()
            }
        }
        ServerConfig {
            host: keep(&self.host, &applied.host, &file.host),
            port: keep(&self.port, &applied.port, &file.port),
            cors_enabled: keep(
                &self.cors_enabled,
                &applied.cors_enabled,
                &file.cors_enabled,
            ),
            api_key: keep(&self.api_key, &applied.api_key, &file.api_key),
            auto_recovery: keep(
                &self.auto_recovery,
                &applied.auto_recovery,
                &file.auto_recovery,
            ),
            predictive_loading: keep(
                &self.predictive_loading,
                &applied.predictive_loading,
                &file.predictive_loading,
            ),
            automatic_health_checks: keep(
                &self.automatic_health_checks,
                &applied.automatic_health_checks,
                &file.automatic_health_checks,
            ),
            jit_load: keep(&self.jit_load, &applied.jit_load, &file.jit_load),
            idle_ttl_secs: keep(
                &self.idle_ttl_secs,
                &applied.idle_ttl_secs,
                &file.idle_ttl_secs,
            ),
            ..self.clone()
        }
    }

    pub fn api_v1_url(&self) -> String {
        format!("{}/v1", self.base_url())
    }
}

/// Access level of a signed-in user or API key. Ordered: `Viewer < Operator < Admin`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Read-only: telemetry, models, logs.
    #[default]
    Viewer,
    /// Viewer plus loading/unloading models, downloads and inference.
    Operator,
    /// Everything, including configuration, runtime installs, users and API keys.
    Admin,
}

impl Role {
    pub const ALL: [Self; 3] = [Self::Viewer, Self::Operator, Self::Admin];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Viewer => "viewer",
            Self::Operator => "operator",
            Self::Admin => "admin",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|r| r.as_str().eq_ignore_ascii_case(value.trim()))
    }
}

/// Web management UI and HTTP management API settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WebConfig {
    /// Serve the browser management UI and `/api` on the gateway port.
    pub enabled: bool,
    /// Externally visible base URL (e.g. `https://enif.example.com`). Required for OIDC
    /// callbacks behind a reverse proxy; also turns on `Secure` cookies when it is `https`.
    pub public_url: Option<String>,
    /// Honor `X-Forwarded-For` / `X-Forwarded-Proto` from a reverse proxy listed in `trusted_proxies`.
    pub trust_proxy_headers: bool,
    /// Reverse proxy IP addresses whose forwarding and identity headers are trusted.
    pub trusted_proxies: Vec<String>,
    /// Lifetime of a browser session in hours.
    pub session_ttl_hours: u64,
}

impl Default for WebConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            public_url: None,
            trust_proxy_headers: false,
            trusted_proxies: vec!["127.0.0.1".to_string(), "::1".to_string()],
            session_ttl_hours: 168,
        }
    }
}

/// OpenID Connect single sign-on (GitLab, Keycloak, Authentik, Entra ID, Google, ...).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OidcConfig {
    pub enabled: bool,
    /// Label on the login button, e.g. "GitLab".
    pub display_name: String,
    /// Issuer URL; `<issuer>/.well-known/openid-configuration` must exist.
    pub issuer_url: String,
    pub client_id: String,
    /// Client secret. The `ENIF_OIDC_CLIENT_SECRET` environment variable overrides it.
    pub client_secret: Option<String>,
    pub scopes: Vec<String>,
    /// Claim holding the login name (falls back to `nickname`, `email`, then `sub`).
    pub username_claim: String,
    /// Claim holding the user's groups (GitLab, Keycloak and Authentik use `groups`).
    pub groups_claim: String,
    /// Only members of at least one of these groups may sign in (empty = anyone at the IdP).
    pub allowed_groups: Vec<String>,
    pub admin_groups: Vec<String>,
    pub operator_groups: Vec<String>,
    /// Create unknown users on first sign-in.
    pub auto_create_users: bool,
    /// Role for users matching no group mapping.
    pub default_role: Role,
}

impl Default for OidcConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            display_name: "Single sign-on".to_string(),
            issuer_url: String::new(),
            client_id: String::new(),
            client_secret: None,
            scopes: vec!["openid".into(), "profile".into(), "email".into()],
            username_claim: "preferred_username".to_string(),
            groups_claim: "groups".to_string(),
            allowed_groups: Vec::new(),
            admin_groups: Vec::new(),
            operator_groups: Vec::new(),
            auto_create_users: true,
            default_role: Role::Viewer,
        }
    }
}

impl OidcConfig {
    pub fn effective_client_secret(&self) -> Option<String> {
        std::env::var("ENIF_OIDC_CLIENT_SECRET")
            .ok()
            .or_else(|| self.client_secret.clone())
            .filter(|s| !s.trim().is_empty())
    }
}

/// Identity supplied by an authenticating reverse proxy (oauth2-proxy, Authelia, Authentik outpost, ...).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProxyAuthConfig {
    pub enabled: bool,
    pub user_header: String,
    pub email_header: String,
    /// Comma-separated group list header.
    pub groups_header: String,
    pub admin_groups: Vec<String>,
    pub operator_groups: Vec<String>,
    pub auto_create_users: bool,
    pub default_role: Role,
}

impl Default for ProxyAuthConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            user_header: "X-Forwarded-User".to_string(),
            email_header: "X-Forwarded-Email".to_string(),
            groups_header: "X-Forwarded-Groups".to_string(),
            admin_groups: Vec::new(),
            operator_groups: Vec::new(),
            auto_create_users: true,
            default_role: Role::Viewer,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AuthConfig {
    /// Allow username/password sign-in for local accounts.
    pub local_login: bool,
    /// Require an API key (or a signed-in session) for `/v1` inference even when no key exists yet.
    pub require_api_key: bool,
    pub oidc: OidcConfig,
    pub proxy: ProxyAuthConfig,
}

impl Default for AuthConfig {
    fn default() -> Self {
        Self {
            local_login: true,
            require_api_key: false,
            oidc: OidcConfig::default(),
            proxy: ProxyAuthConfig::default(),
        }
    }
}

/// Another Enif server this one forwards requests to when acting as a cluster master.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClusterNode {
    /// Local model IDs to copy to this worker when absent.
    pub replicate: Vec<String>,
    /// Unique display name.
    pub name: String,
    /// Base URL of the worker, e.g. `http://gpu-2:1234`.
    pub url: String,
    /// API key created on the worker (Operator scope: inference plus status).
    pub api_key: Option<String>,
    /// Temporarily exclude the node from routing without deleting it.
    pub enabled: bool,
}

impl Default for ClusterNode {
    fn default() -> Self {
        Self {
            replicate: Vec::new(),
            name: String::new(),
            url: String::new(),
            api_key: None,
            enabled: true,
        }
    }
}

/// Master mode: load-balance `/v1` requests across this server and worker nodes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClusterConfig {
    pub accept_replicas: bool,
    pub enabled: bool,
    /// Also run models on this server's own GPUs (otherwise it only routes).
    pub serve_locally: bool,
    /// Allow authenticated operators/workers to self-register via `POST /api/cluster/register`.
    #[serde(default)]
    pub allow_worker_registration: bool,
    pub nodes: Vec<ClusterNode>,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            serve_locally: true,
            accept_replicas: false,
            allow_worker_registration: false,
            nodes: Vec::new(),
        }
    }
}

/// A second (third, …) configuration of one model file, e.g. a long-context or CPU-expert
/// variant. It appears as its own model `id` with its own load preset (`model_presets[id]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelVariant {
    /// Model id clients and presets use.
    pub id: String,
    /// Id of the model file it is based on.
    pub model: String,
    #[serde(default)]
    pub display_name: Option<String>,
}

/// Wire protocol of an external model provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    /// Any `/chat/completions` endpoint (OpenAI, OpenRouter, DeepSeek, Groq, Mistral, Ollama, ...).
    #[default]
    OpenAi,
    /// Anthropic Messages API.
    Anthropic,
    /// Google Gemini `generateContent` API.
    Gemini,
}

impl ProviderKind {
    pub fn default_base_url(self) -> &'static str {
        match self {
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com/v1",
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta",
        }
    }
}

/// A model an external provider offers through Enif.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderModel {
    /// The provider's model id (e.g. `gpt-5.1`, `claude-sonnet-4-5`); clients use `<provider>/<id>`.
    pub id: String,
    /// US dollars per million input tokens (for cost statistics).
    pub input_price_per_mtok: Option<f64>,
    /// US dollars per million output tokens.
    pub output_price_per_mtok: Option<f64>,
    /// US dollars per million cached input tokens (defaults to the input price).
    pub cached_price_per_mtok: Option<f64>,
    pub context_length: Option<u64>,
}

/// An external model API that requests can be routed to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderConfig {
    /// Unique name; models appear as `<name>/<model id>`.
    pub name: String,
    pub kind: ProviderKind,
    /// API base URL (including the version path, e.g. `https://openrouter.ai/api/v1`).
    pub base_url: String,
    /// API key; never returned by the management API.
    pub api_key: Option<String>,
    pub enabled: bool,
    /// Models exposed to clients.
    pub models: Vec<ProviderModel>,
    /// Extra HTTP headers sent with every request (e.g. attribution headers some gateways want).
    pub headers: BTreeMap<String, String>,
}

impl ProviderConfig {
    /// The API address without a trailing slash: `base_url`, or the kind's official address
    /// when it is empty (hand-written entries may leave it out).
    pub fn endpoint(&self) -> String {
        let url = self.base_url.trim().trim_end_matches('/');
        if url.is_empty() {
            self.kind.default_base_url().to_string()
        } else {
            url.to_string()
        }
    }
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: ProviderKind::OpenAi,
            base_url: String::new(),
            api_key: None,
            enabled: true,
            models: Vec::new(),
            headers: BTreeMap::new(),
        }
    }
}

/// Reasoning / thinking effort level for routing conditions and request overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Some(Self::None),
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" | "xhigh" | "max" => Some(Self::High),
            _ => None,
        }
    }
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Request-time inference parameters a routing preset or rule can apply to routed calls.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RouteRequestSettings {
    /// When `false` (default), fields are only applied if the client omitted them.
    /// When `true`, configured fields overwrite whatever the client sent.
    #[serde(default, skip_serializing_if = "is_false")]
    pub override_client: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

impl RouteRequestSettings {
    pub fn is_empty(&self) -> bool {
        self.reasoning_effort.is_none()
            && self.temperature.is_none()
            && self.top_p.is_none()
            && self.max_tokens.is_none()
    }
}

/// When a routing rule applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "type")]
pub enum RouteCondition {
    /// The prompt is estimated at `min_tokens` or more.
    LongContext { min_tokens: u64 },
    /// The request offers tools (function calling).
    Tools,
    /// The request contains images.
    Images,
    /// The client asks for reasoning (Anthropic `thinking` or OpenAI `reasoning_effort`).
    /// When `effort` is `None`, matches any non-`none` reasoning request.
    /// When `effort` is `Some(level)`, matches that specific effort level.
    Reasoning {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        effort: Option<ReasoningEffort>,
    },
}

/// Sends matching requests to other targets and/or applies request settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteRule {
    pub when: RouteCondition,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub and: Vec<RouteCondition>,
    /// Ordered fallback list of model ids for matching requests (empty inherits preset targets).
    #[serde(default)]
    pub targets: Vec<String>,
    /// Request-time parameter defaults or overrides layered on top of the preset's settings.
    #[serde(default, skip_serializing_if = "RouteRequestSettings::is_empty")]
    pub settings: RouteRequestSettings,
}

/// A virtual model: clients ask for its name, Enif picks the target and request settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RoutePreset {
    /// Model name clients use (shown in `/v1/models`).
    pub name: String,
    pub description: String,
    /// Other model names that map to this preset; `*` matches any text (e.g. `claude-*-haiku-*`).
    pub aliases: Vec<String>,
    /// Ordered fallback list: local models, cluster models or `<provider>/<model>`.
    pub targets: Vec<String>,
    /// Default or forced request parameters (thinking effort, sampling, max tokens).
    #[serde(default, skip_serializing_if = "RouteRequestSettings::is_empty")]
    pub settings: RouteRequestSettings,
    /// Checked in order; the first matching rule's targets and settings are applied.
    pub rules: Vec<RouteRule>,
    pub enabled: bool,
}

impl Default for RoutePreset {
    fn default() -> Self {
        Self {
            name: String::new(),
            description: String::new(),
            aliases: Vec::new(),
            targets: Vec::new(),
            settings: RouteRequestSettings::default(),
            rules: Vec::new(),
            enabled: true,
        }
    }
}

/// Which inference engine binary runs a model slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelEngine {
    /// `llama-server` (llama.cpp): LLMs, VLMs, embeddings, and rerankers.
    #[default]
    LlamaCpp,
    /// `whisper-server` (whisper.cpp): speech-to-text transcriptions and translations.
    WhisperCpp,
    /// `sd-server` (stable-diffusion.cpp): image generation and editing.
    StableDiffusionCpp,
    /// Managed ONNX Runtime engine (`enif onnx-serve --ort-lib <lib>`): speech and transcription models.
    Onnx,
    /// `mlx_lm.server` (Apple Silicon MLX): native Metal-accelerated safetensors LLMs.
    Mlx,
}

impl ModelEngine {
    pub const ALL: [Self; 5] = [
        Self::LlamaCpp,
        Self::WhisperCpp,
        Self::StableDiffusionCpp,
        Self::Onnx,
        Self::Mlx,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::WhisperCpp => "whisper.cpp",
            Self::StableDiffusionCpp => "stable-diffusion.cpp",
            Self::Onnx => "ONNX Runtime",
            Self::Mlx => "MLX",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama",
            Self::WhisperCpp => "whisper",
            Self::StableDiffusionCpp => "sd",
            Self::Onnx => "onnx",
            Self::Mlx => "mlx",
        }
    }

    /// Returns `true` when this engine is supported on the current host OS and CPU architecture.
    pub fn is_supported_on_host(self) -> bool {
        !matches!(self, Self::Mlx) || cfg!(all(target_os = "macos", target_arch = "aarch64"))
    }

    /// Ships inside Enif itself without a separate managed runtime download.
    /// All inference engines now use managed downloadable runtimes.
    pub fn is_built_in(self) -> bool {
        false
    }

    /// Runs on the CPU only for every model of this engine.
    /// ONNX Runtime supports both CPU-only families (`tiny-voca`) and GPU-accelerated families
    /// (`Kokoro`, `Parakeet TDT`), so GPU usage is determined per model and preset.
    pub fn is_cpu_only(self) -> bool {
        false
    }

    pub fn binary_name(self) -> &'static str {
        match self {
            Self::LlamaCpp => {
                if cfg!(windows) {
                    "llama-server.exe"
                } else {
                    "llama-server"
                }
            }
            Self::WhisperCpp => {
                if cfg!(windows) {
                    "whisper-server.exe"
                } else {
                    "whisper-server"
                }
            }
            Self::StableDiffusionCpp => {
                if cfg!(windows) {
                    "sd-server.exe"
                } else {
                    "sd-server"
                }
            }
            // Served by the `enif` CLI executable (`enif onnx-serve`).
            Self::Onnx => {
                if cfg!(windows) {
                    "enif.exe"
                } else {
                    "enif"
                }
            }
            Self::Mlx => "mlx_lm.server",
        }
    }
}

/// Which GitHub repository `enif runtime install` downloads `llama-server` releases from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeChannel {
    /// Official upstream `ggml-org/llama.cpp` releases.
    #[default]
    Official,
    /// Enif's `rennerdo30/llama.cpp` `enif` fork (adds hot-expert pinning, expert profiling,
    /// MoE cache scratch borrowing, and Linux CUDA builds).
    EnifFork,
}

impl RuntimeChannel {
    pub fn github_repo(self) -> &'static str {
        match self {
            Self::Official => "ggml-org/llama.cpp",
            Self::EnifFork => "rennerdo30/llama.cpp",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Official => "Official",
            Self::EnifFork => "Enif fork",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub models_dir: PathBuf,
    pub extra_model_dirs: Vec<PathBuf>,
    pub runtime_dir: PathBuf,
    pub custom_llama_server_path: Option<PathBuf>,
    pub custom_whisper_server_path: Option<PathBuf>,
    pub custom_sd_server_path: Option<PathBuf>,
    #[serde(default)]
    pub custom_onnx_runtime_path: Option<PathBuf>,
    #[serde(default)]
    pub custom_mlx_python_path: Option<PathBuf>,
    /// llama.cpp release channel (`official` or `enif_fork`).
    pub runtime_channel: RuntimeChannel,
    /// llama.cpp build to install (e.g. `b13171` or `enif-b1`); `None` installs the newest one.
    pub runtime_build: Option<String>,
    pub backend_preference: BackendPreference,
    pub server: ServerConfig,
    pub default_preset: LoadPreset,
    pub model_presets: BTreeMap<String, LoadPreset>,
    pub hf_token: Option<String>,
    pub web: WebConfig,
    pub auth: AuthConfig,
    pub cluster: ClusterConfig,
    /// External model APIs requests can be routed to.
    pub providers: Vec<ProviderConfig>,
    /// Virtual models with fallback lists and routing rules.
    pub presets: Vec<RoutePreset>,
    /// Extra named load configurations of model files (each with its own load preset).
    pub model_variants: Vec<ModelVariant>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            models_dir: default_models_dir(),
            extra_model_dirs: Vec::new(),
            runtime_dir: default_runtime_dir(),
            custom_llama_server_path: None,
            custom_whisper_server_path: None,
            custom_sd_server_path: None,
            custom_onnx_runtime_path: None,
            custom_mlx_python_path: None,
            runtime_channel: RuntimeChannel::Official,
            runtime_build: None,
            backend_preference: BackendPreference::Auto,
            server: ServerConfig::default(),
            default_preset: LoadPreset::default(),
            model_presets: BTreeMap::new(),
            hf_token: None,
            web: WebConfig::default(),
            auth: AuthConfig::default(),
            cluster: ClusterConfig::default(),
            providers: Vec::new(),
            presets: Vec::new(),
            model_variants: Vec::new(),
        }
    }
}

impl AppConfig {
    pub fn all_model_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = Vec::with_capacity(1 + self.extra_model_dirs.len());
        dirs.push(self.models_dir.clone());
        for d in &self.extra_model_dirs {
            if !dirs.contains(d) {
                dirs.push(d.clone());
            }
        }
        dirs
    }

    pub fn preset_for(&self, model_id: &str) -> LoadPreset {
        self.model_presets
            .get(model_id)
            .cloned()
            .unwrap_or_else(|| self.default_preset.clone())
    }

    pub fn load_from(path: &Path) -> Result<Self, ConfigError> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)?;
        Ok(toml::from_str(&raw)?)
    }

    pub fn load_or_default() -> Self {
        let path = default_config_path();
        match Self::load_from(&path) {
            Ok(cfg) => cfg,
            Err(err) => {
                // Saving later writes the defaults over the file, so keep the broken one.
                let backup = path.with_file_name(format!(
                    "config.invalid-{}.toml",
                    chrono::Utc::now().format("%Y%m%d-%H%M%S")
                ));
                match std::fs::copy(&path, &backup) {
                    Ok(_) => tracing::warn!(
                        "Failed to read config at {}: {err}; using defaults. The file was copied to {}",
                        path.display(),
                        backup.display()
                    ),
                    Err(_) => tracing::warn!(
                        "Failed to read config at {}: {err}; using defaults",
                        path.display()
                    ),
                }
                Self::default()
            }
        }
    }

    pub fn save_to(&self, path: &Path) -> Result<(), ConfigError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let serialized = toml::to_string_pretty(self)?;
        write_private_file(path, serialized.as_bytes())?;
        Ok(())
    }

    pub fn save(&self) -> Result<(), ConfigError> {
        self.save_to(&default_config_path())
    }
}

/// Owner-only (`0600` on Unix) file mode for files that may hold secrets.
#[cfg(unix)]
const PRIVATE_FILE_MODE: u32 = 0o600;

/// Atomically writes `contents` to `path` (temp file + rename), readable only by the owner on Unix.
pub fn write_private_file(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(PRIVATE_FILE_MODE);
        }
        let mut file = opts.open(&tmp)?;
        std::io::Write::write_all(&mut file, contents)?;
        file.sync_all()?;
    }
    #[cfg(unix)]
    keep_owner(path, &tmp);
    std::fs::rename(&tmp, path)
}

/// Gives the new file the owner of the file it replaces (or of its folder). Without this, an
/// admin running `enif user …` as root on a system install leaves a root-owned `auth.json` that
/// the service account cannot read. Only root can change owners; for others this is a no-op.
#[cfg(unix)]
fn keep_owner(path: &Path, tmp: &Path) {
    use std::os::unix::fs::MetadataExt;
    let reference = std::fs::metadata(path).or_else(|_| {
        path.parent()
            .map_or(Err(std::io::ErrorKind::NotFound.into()), std::fs::metadata)
    });
    if let (Ok(want), Ok(have)) = (reference, std::fs::metadata(tmp))
        && (want.uid() != have.uid() || want.gid() != have.gid())
        && let Err(err) = std::os::unix::fs::chown(tmp, Some(want.uid()), Some(want.gid()))
    {
        tracing::debug!("Cannot keep the owner of {}: {err}", path.display());
    }
}

/// Directory override for headless/service installs (`ENIF_HOME`): config, auth data,
/// models and runtimes all live below it instead of the per-user OS directories.
fn enif_home() -> Option<PathBuf> {
    std::env::var_os("ENIF_HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

pub fn project_dirs() -> Option<ProjectDirs> {
    ProjectDirs::from("dev", "rennerdo30", "enif")
}

pub fn default_config_path() -> PathBuf {
    if let Some(home) = enif_home() {
        return home.join("config.toml");
    }
    project_dirs()
        .map(|d| d.config_dir().join("config.toml"))
        .unwrap_or_else(|| PathBuf::from("enif-config.toml"))
}

pub fn default_data_dir() -> PathBuf {
    if let Some(home) = enif_home() {
        return home;
    }
    project_dirs()
        .map(|d| d.data_local_dir().to_path_buf())
        .unwrap_or_else(|| PathBuf::from(".enif"))
}

pub fn default_models_dir() -> PathBuf {
    default_data_dir().join("models")
}

pub fn default_runtime_dir() -> PathBuf {
    default_data_dir().join("runtime")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_urls_for_wildcard_and_ipv6_binds() {
        let mut s = ServerConfig {
            port: 1234,
            ..ServerConfig::default()
        };
        for (host, url) in [
            ("0.0.0.0", "http://127.0.0.1:1234"),
            ("::", "http://[::1]:1234"),
            ("[::]", "http://[::1]:1234"),
            ("fe80::1", "http://[fe80::1]:1234"),
            ("gpu-server-1", "http://gpu-server-1:1234"),
        ] {
            s.host = host.into();
            assert_eq!(s.base_url(), url, "{host}");
        }
    }

    #[test]
    fn summary_shows_the_mlx_kv_setting() {
        let mut preset = LoadPreset::default();
        assert!(preset.summary(ModelEngine::Mlx).contains("KV:f16"));
        preset.mlx_kv_bits = Some(8);
        assert!(preset.summary(ModelEngine::Mlx).contains("KV:8-bit"));
        assert!(!preset.summary(ModelEngine::Mlx).contains("KV:f16"));
        // Only MLX uses the setting, also when the default preset has it.
        assert!(preset.summary(ModelEngine::LlamaCpp).contains("KV:f16"));
    }

    #[test]
    fn command_line_values_are_not_saved_but_later_edits_are() {
        let file = ServerConfig {
            port: 1234,
            host: "127.0.0.1".into(),
            ..ServerConfig::default()
        };
        let applied = ServerConfig {
            port: 8080,
            host: "0.0.0.0".into(),
            ..file.clone()
        };
        // An admin changes an unrelated setting and, separately, the host.
        let current = ServerConfig {
            jit_load: !file.jit_load,
            host: "10.0.0.5".into(),
            ..applied.clone()
        };
        let saved = current.without_overrides(&applied, &file);
        assert_eq!(saved.port, 1234, "flag value stays out of the file");
        assert_eq!(saved.host, "10.0.0.5", "an edit after start is saved");
        assert_eq!(saved.jit_load, !file.jit_load, "other edits are saved");
    }
}
