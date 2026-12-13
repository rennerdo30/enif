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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoadPreset {
    /// `None` = auto/offload all layers (`-ngl 999`). `Some(0)` = CPU only.
    pub gpu_layers: Option<u32>,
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
    /// Concurrent request slots inside `llama-server` (`-np`).
    pub parallel_slots: u32,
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
    /// Extra verbatim CLI arguments appended to `llama-server`.
    pub extra_args: Vec<String>,
}

impl Default for LoadPreset {
    fn default() -> Self {
        Self {
            gpu_layers: None,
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
            parallel_slots: 1,
            moe_offload: MoeOffloadMode::Auto,
            moe_cpu_layers: None,
            moe_cache_mib: None,
            moe_cache_cpu_share: None,
            moe_direct_io: MoeDirectIoMode::Auto,
            extra_args: Vec::new(),
        }
    }
}

impl LoadPreset {
    pub fn summary(&self) -> String {
        let ngl = match self.gpu_layers {
            None => "GPU: All".to_string(),
            Some(0) => "CPU".to_string(),
            Some(n) => format!("GPU: {n}L"),
        };
        let fa = if self.flash_attention { "FA" } else { "no-FA" };
        let kv = if self.kv_cache_k == self.kv_cache_v {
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
        format!("{ngl} · ctx {} · {fa} · {kv}{moe}", self.context_length)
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
    /// Unload models idle longer than this many seconds (`0` disables auto-unload).
    pub idle_ttl_secs: u64,
    pub max_loaded_models: usize,
    pub auto_start_server: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 1234,
            cors_enabled: true,
            api_key: None,
            jit_load: true,
            idle_ttl_secs: 1800,
            max_loaded_models: 4,
            auto_start_server: true,
        }
    }
}

impl ServerConfig {
    pub fn base_url(&self) -> String {
        let display_host = if self.host == "0.0.0.0" {
            "127.0.0.1"
        } else {
            &self.host
        };
        format!("http://{display_host}:{}", self.port)
    }

    pub fn api_v1_url(&self) -> String {
        format!("{}/v1", self.base_url())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub models_dir: PathBuf,
    pub extra_model_dirs: Vec<PathBuf>,
    pub runtime_dir: PathBuf,
    pub custom_llama_server_path: Option<PathBuf>,
    pub backend_preference: BackendPreference,
    pub server: ServerConfig,
    pub default_preset: LoadPreset,
    pub model_presets: BTreeMap<String, LoadPreset>,
    pub hf_token: Option<String>,
    pub minimize_to_tray: bool,
    pub run_at_login: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            models_dir: default_models_dir(),
            extra_model_dirs: Vec::new(),
            runtime_dir: default_runtime_dir(),
            custom_llama_server_path: None,
            backend_preference: BackendPreference::Auto,
            server: ServerConfig::default(),
            default_preset: LoadPreset::default(),
            model_presets: BTreeMap::new(),
            hf_token: None,
            minimize_to_tray: true,
            run_at_login: false,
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
                tracing::warn!("Failed to read config at {}: {err}; using defaults", path.display());
                Self::default()
            }
        }
    }

    pub fn save_to(&self, path: &Path) -> Result<(), ConfigError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let serialized = toml::to_string_pretty(self)?;
        std::fs::write(path, serialized)?;
        Ok(())
    }

    pub fn save(&self) -> Result<(), ConfigError> {
        self.save_to(&default_config_path())
    }
}

pub fn project_dirs() -> Option<ProjectDirs> {
    ProjectDirs::from("dev", "rennerdo30", "enif")
}

pub fn default_config_path() -> PathBuf {
    project_dirs()
        .map(|d| d.config_dir().join("config.toml"))
        .unwrap_or_else(|| PathBuf::from("enif-config.toml"))
}

pub fn default_data_dir() -> PathBuf {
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
