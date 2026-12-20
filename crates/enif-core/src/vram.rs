use serde::{Deserialize, Serialize};

use crate::config::{BackendPreference, LoadPreset, ModelEngine, MoeDirectIoMode, MoeOffloadMode};
use crate::gguf::GgufMetadata;
use crate::models::LocalModel;

const MIB: u64 = 1024 * 1024;
/// RAM of an ONNX model per parallel request, as a multiple of its files (weights plus ONNX Runtime arenas).
const ONNX_RAM_FACTOR: u64 = 3;
/// Smallest RAM reservation of an ONNX model.
const ONNX_MIN_RAM: u64 = 128 * MIB;
/// Rough recurrent (SSM / linear attention) state per slot and layer, in bytes per embedding
/// dimension (convolution and state matrices in f32).
const RECURRENT_STATE_BYTES_PER_DIM: f64 = 64.0;

/// `--override-tensor` buffer that keeps tensors in host memory.
const CPU_BUFFER: &str = "cpu";

/// `pattern=buffer` rules of `-ot` / `--override-tensor` arguments.
fn override_rules(extra_args: &[String]) -> Vec<(String, String)> {
    let mut values = Vec::new();
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        if let Some(v) = arg
            .strip_prefix("--override-tensor=")
            .or_else(|| arg.strip_prefix("-ot="))
        {
            values.push(v.to_string());
        } else if (arg == "-ot" || arg == "--override-tensor")
            && let Some(v) = iter.next()
        {
            values.push(v.clone());
        }
    }
    values
        .iter()
        .flat_map(|v| v.split(','))
        .filter_map(|rule| {
            let (pattern, buffer) = rule.rsplit_once('=')?;
            Some((
                pattern.trim().to_string(),
                buffer.trim().to_ascii_lowercase(),
            ))
        })
        .collect()
}

/// Bytes of tensors the preset pins to host memory with `--override-tensor …=CPU`.
pub fn cpu_pinned_bytes(metadata: Option<&GgufMetadata>, preset: &LoadPreset) -> u64 {
    let Some(meta) = metadata.filter(|m| !m.tensors.is_empty()) else {
        return 0;
    };
    let patterns: Vec<regex::Regex> = override_rules(&preset.extra_args)
        .into_iter()
        .filter(|(_, buffer)| buffer == CPU_BUFFER)
        .filter_map(|(p, _)| regex::Regex::new(&p).ok())
        .collect();
    if patterns.is_empty() {
        return 0;
    }
    meta.tensors
        .iter()
        .filter(|t| patterns.iter().any(|p| p.is_match(&t.name)))
        .map(|t| t.bytes)
        .sum()
}

/// Model weights llama.cpp puts in GPU memory: the tensor table (exact) minus the input token
/// embeddings (always kept in host memory) and tensors pinned to the CPU by `--override-tensor`.
/// Falls back to the file size when the tensor table is incomplete (split GGUF files).
pub fn gpu_weight_bytes(
    file_bytes: u64,
    metadata: Option<&GgufMetadata>,
    preset: &LoadPreset,
) -> u64 {
    match metadata
        .and_then(|m| m.tensor_summary.as_ref())
        .filter(|t| t.complete && t.total_bytes > 0)
    {
        Some(summary) => summary
            .total_bytes
            .saturating_sub(summary.token_embd_bytes)
            .saturating_sub(cpu_pinned_bytes(metadata, preset)),
        None => file_bytes.saturating_sub(cpu_pinned_bytes(metadata, preset)),
    }
}

/// Layers per GPU for `--tensor-split` when `-ncmoe` keeps the experts of the first
/// `cpu_moe_layers` layers in host memory: those layers are light on the GPU, so an even split
/// would leave the first GPU underused. Layers are assigned in order, balancing their real GPU
/// bytes against each GPU's free memory. `None` without per-layer sizes or with a single GPU.
pub fn moe_layer_split(
    metadata: Option<&GgufMetadata>,
    cpu_moe_layers: u32,
    gpu_free_bytes: &[u64],
) -> Option<Vec<u32>> {
    let summary = metadata?
        .tensor_summary
        .as_ref()
        .filter(|t| t.complete && !t.layers.is_empty())?;
    let free_total: u64 = gpu_free_bytes.iter().sum();
    if gpu_free_bytes.len() < 2 || free_total == 0 {
        return None;
    }
    let layer_bytes: Vec<u64> = summary
        .layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            l.dense
                + if (i as u32) < cpu_moe_layers {
                    0
                } else {
                    l.experts
                }
        })
        .collect();
    let total: u64 = layer_bytes.iter().sum();
    let mut counts = vec![0u32; gpu_free_bytes.len()];
    let (mut gpu, mut used, mut share) = (0usize, 0u64, gpu_free_bytes[0]);
    for bytes in layer_bytes {
        // Move on once this GPU's share of the total (by free memory) is filled.
        while gpu + 1 < counts.len()
            && (used + bytes / 2) as f64 > total as f64 * share as f64 / free_total as f64
        {
            gpu += 1;
            share += gpu_free_bytes[gpu];
        }
        counts[gpu] += 1;
        used += bytes;
    }
    Some(counts)
}

/// Exact routed-expert bytes from the tensor table, if available.
fn expert_bytes(metadata: Option<&GgufMetadata>) -> Option<u64> {
    let summary = metadata?.tensor_summary.as_ref().filter(|t| t.complete)?;
    let experts: u64 = summary.layers.iter().map(|l| l.experts).sum();
    (experts > 0).then_some(experts)
}
const CACHE_GRANULARITY_MIB: u64 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramFitLevel {
    /// Model weights, KV cache, and compute buffers fit completely inside available GPU VRAM.
    FullGpu,
    /// Model exceeds GPU VRAM but fits in combined VRAM + system RAM via partial/MoE offload.
    PartialOffload,
    /// MoE model exceeds RAM as well, but dense trunk fits and routed experts stream from NVMe via Direct I/O.
    NvmeStreaming,
    /// Model exceeds available VRAM + system RAM headroom.
    TooLarge,
    /// Hardware VRAM could not be determined.
    Unknown,
}

impl VramFitLevel {
    pub fn label(self) -> &'static str {
        match self {
            Self::FullGpu => "Full GPU",
            Self::PartialOffload => "Partial Offload",
            Self::NvmeStreaming => "NVMe Stream",
            Self::TooLarge => "Too Large",
            Self::Unknown => "Unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeOffloadAction {
    /// Keep MoE experts on their normal layer device (no `-cmoe` / `-ncmoe`).
    None,
    /// Keep all routed MoE expert weights on host (`-cmoe`).
    AllCpu,
    /// Keep the first `N` layers' routed MoE expert weights on host (`-ncmoe N`).
    FirstNLayers(u32),
}

impl MoeOffloadAction {
    pub fn is_offloading(self) -> bool {
        !matches!(self, Self::None)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoePlan {
    pub is_moe: bool,
    pub action: MoeOffloadAction,
    /// Resolved `--moe-cache-mib` budget (`0` = disabled).
    pub cache_mib: u32,
    /// Resolved `--moe-pin-mib` budget for permanently pinned hot experts (`0` = disabled).
    #[serde(default)]
    pub pin_mib: u32,
    /// Resolved `--moe-cache-cpu-share` (`0.0..=1.0`).
    pub cpu_share: f32,
    /// Direct I/O mode configured in preset (`Auto` lets llama.cpp decide at >1.2x free RAM).
    pub direct_io: MoeDirectIoMode,
    /// True when Direct I/O NVMe streaming is forced on or expected to auto-trigger.
    pub expected_direct_io: bool,
    /// Estimated routed MoE expert weight bytes across all layers.
    pub moe_weights_bytes: u64,
    /// Estimated non-MoE weight bytes (attention, embeddings, dense layers, shared experts).
    pub dense_weights_bytes: u64,
    /// Estimated VRAM footprint under this MoE plan (dense + resident experts + KV + compute + GPU cache).
    pub estimated_vram_bytes: u64,
    /// Estimated host-mapped or NVMe-streamed expert weight bytes under this plan.
    pub host_expert_bytes: u64,
}

impl MoePlan {
    pub fn short_summary(&self) -> Option<String> {
        let offload = match self.action {
            MoeOffloadAction::None => return None,
            MoeOffloadAction::AllCpu => "-cmoe".to_string(),
            MoeOffloadAction::FirstNLayers(n) => format!("-ncmoe {n}"),
        };
        let mut parts = vec![offload];
        if self.cache_mib > 0 {
            parts.push(format!("cache {} MiB", self.cache_mib));
            if self.cpu_share > 0.001 {
                parts.push(format!("cpu {:.0}%", self.cpu_share * 100.0));
            }
        }
        if self.pin_mib > 0 {
            parts.push(format!("pin {} MiB", self.pin_mib));
        }
        match self.direct_io {
            MoeDirectIoMode::ForceOn => parts.push("Direct I/O".to_string()),
            MoeDirectIoMode::ForceOff => parts.push("mmap".to_string()),
            MoeDirectIoMode::Auto if self.expected_direct_io => {
                parts.push("NVMe Direct I/O".to_string())
            }
            MoeDirectIoMode::Auto => {}
        }
        Some(parts.join(" · "))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VramEstimate {
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub compute_overhead_bytes: u64,
    pub total_required_bytes: u64,
    pub available_vram_bytes: u64,
    pub available_ram_bytes: u64,
    pub fit: VramFitLevel,
    pub recommended_gpu_layers: Option<u32>,
    pub total_layers: Option<u32>,
    #[serde(default)]
    pub moe_plan: Option<MoePlan>,
}

fn compute_kv_and_overhead(
    weights_bytes: u64,
    metadata: Option<&GgufMetadata>,
    preset: &LoadPreset,
) -> (Option<u32>, u64, u64) {
    let ctx = u64::from(preset.context_length.max(512));
    let parallel = u64::from(preset.effective_parallel_slots());

    let (layers, kv_cache_bytes) = if let Some(meta) = metadata {
        let layers = meta.block_count.unwrap_or(32);
        let embed = meta.embedding_length.unwrap_or(4096);
        let heads = meta.attention_head_count.unwrap_or(32).max(1);
        let default_head_dim = (embed / heads).max(64);
        let k_dim = meta
            .attention_key_length
            .unwrap_or(default_head_dim)
            .max(32);
        let v_dim = meta.attention_value_length.unwrap_or(k_dim).max(32);
        let k_bpe = preset.kv_cache_k.bytes_per_element();
        let v_bpe = preset.kv_cache_v.bytes_per_element();
        // `-c` is the total context shared by all slots (llama.cpp divides it, it does not
        // multiply it). Sliding-window layers only keep the window per slot plus one batch.
        let ctx_f = ctx as f64;
        let window_tokens = meta.sliding_window.map_or(ctx_f, |w| {
            (f64::from(w) * parallel as f64 + f64::from(preset.ubatch_size.max(1))).min(ctx_f)
        });
        let kv_bytes: f64 = match meta.kv_lora_rank {
            // Multi-head latent attention caches one compressed latent (+ RoPE part) per layer.
            Some(rank) if rank > 0 => {
                let rope = meta.rope_dimension_count.unwrap_or(0);
                f64::from(layers) * ctx_f * f64::from(rank + rope) * k_bpe
            }
            _ => meta
                .kv_layers()
                .iter()
                .filter(|l| l.heads > 0)
                .map(|l| {
                    let tokens = if l.sliding { window_tokens } else { ctx_f };
                    f64::from(l.heads)
                        * (f64::from(k_dim) * k_bpe + f64::from(v_dim) * v_bpe)
                        * tokens
                })
                .sum(),
        };
        // Recurrent layers keep a fixed state per slot, independent of the context.
        let recurrent = meta.kv_layers().iter().filter(|l| l.heads == 0).count() as f64;
        let state = recurrent * parallel as f64 * f64::from(embed) * RECURRENT_STATE_BYTES_PER_DIM;
        let kv_bytes = ((kv_bytes + state) as u64).max(16 * MIB);
        (Some(layers), kv_bytes)
    } else {
        // Pre-download fallback when only file size is known (~12% of weights at 8K ctx, scaled linearly).
        let scale = ctx as f64 / 8192.0;
        let kv_factor =
            (preset.kv_cache_k.bytes_per_element() + preset.kv_cache_v.bytes_per_element()) / 4.0;
        let est = ((weights_bytes as f64) * 0.12 * scale * kv_factor) as u64;
        (None, est.max(64 * MIB))
    };

    // Runtime & compute graph reserve (~384 MiB base + ~4% weights for scratch activations).
    let compute_overhead_bytes = (384 * MIB) + (weights_bytes / 25);
    (layers, kv_cache_bytes, compute_overhead_bytes)
}

/// Resolves concrete `llama.cpp` MoE offload & GPU cache parameters (`-cmoe`, `-ncmoe`,
/// `--moe-cache-mib`, `--moe-cache-cpu-share`, `LLAMA_MOE_CACHE_DIRECT_IO`) from GGUF MoE metadata,
/// user preset overrides, and available VRAM/RAM.
pub fn resolve_moe_plan(
    weights_bytes: u64,
    metadata: Option<&GgufMetadata>,
    preset: &LoadPreset,
    available_vram_bytes: u64,
    available_ram_bytes: u64,
    backend: BackendPreference,
) -> MoePlan {
    let weights_bytes = gpu_weight_bytes(weights_bytes, metadata, preset);
    let (_, kv_cache_bytes, compute_overhead_bytes) =
        compute_kv_and_overhead(weights_bytes, metadata, preset);
    let is_moe = metadata.is_some_and(GgufMetadata::is_moe);
    let moe_frac = metadata.map_or(0.0, GgufMetadata::estimated_moe_weight_fraction);
    let moe_weights_bytes = expert_bytes(metadata)
        .unwrap_or(((weights_bytes as f64) * moe_frac) as u64)
        .min(weights_bytes);
    let dense_weights_bytes = weights_bytes.saturating_sub(moe_weights_bytes);
    let total_required_bytes = weights_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(compute_overhead_bytes);

    let cpu_only = backend == BackendPreference::Cpu
        || preset.gpu_layers == Some(0)
        || available_vram_bytes == 0;
    let safe_vram_full = (available_vram_bytes as f64 * 0.95) as u64;
    let safe_vram_cache = (available_vram_bytes as f64 * 0.88) as u64;

    let total_moe_layers = metadata
        .map(GgufMetadata::moe_layer_count)
        .filter(|&l| l > 0)
        .or_else(|| metadata.and_then(|m| m.block_count))
        .unwrap_or(1);

    let dense_base = dense_weights_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(compute_overhead_bytes);
    let total_vram_headroom = safe_vram_cache.saturating_sub(dense_base);
    let per_layer_expert_bytes = if total_moe_layers > 0 {
        moe_weights_bytes / u64::from(total_moe_layers)
    } else {
        0
    };
    let would_stream_nvme =
        available_ram_bytes > 0 && (moe_weights_bytes as f64) > (available_ram_bytes as f64 * 1.2);

    let action = match preset.moe_offload {
        MoeOffloadMode::Off => MoeOffloadAction::None,
        MoeOffloadMode::Auto => {
            if !is_moe || cpu_only || total_required_bytes <= safe_vram_full {
                MoeOffloadAction::None
            } else if !would_stream_nvme
                && per_layer_expert_bytes > 0
                && total_moe_layers >= 4
                && total_vram_headroom >= per_layer_expert_bytes.saturating_mul(2)
            {
                // Benchmark-validated strategy: when experts fit in RAM and a meaningful share
                // (>=20%) of MoE layers fit statically in VRAM, pin maximum whole layers on GPU
                // via `-ncmoe` (reserving explicit cache/pin budgets if the user requested them).
                let cache_reserve = preset
                    .moe_cache_mib
                    .map(|m| u64::from(m).saturating_mul(MIB))
                    .unwrap_or(0);
                let pin_reserve = preset
                    .moe_pin_mib
                    .map(|m| u64::from(m).saturating_mul(MIB))
                    .unwrap_or(0);
                let static_budget = total_vram_headroom
                    .saturating_sub(cache_reserve)
                    .saturating_sub(pin_reserve);
                let resident = (static_budget / per_layer_expert_bytes)
                    .min(u64::from(total_moe_layers.saturating_sub(1)))
                    as u32;
                if resident > 0 && f64::from(resident) / f64::from(total_moe_layers) >= 0.20 {
                    MoeOffloadAction::FirstNLayers(total_moe_layers.saturating_sub(resident))
                } else {
                    MoeOffloadAction::AllCpu
                }
            } else {
                // NVMe-streaming or very low VRAM ratio: offload all routed experts (`-cmoe`) and
                // dedicate all VRAM headroom to the shared dynamic LRU expert cache.
                MoeOffloadAction::AllCpu
            }
        }
        MoeOffloadMode::AllCpu => {
            if cpu_only {
                MoeOffloadAction::None
            } else {
                MoeOffloadAction::AllCpu
            }
        }
        MoeOffloadMode::FirstNLayers => {
            if cpu_only {
                MoeOffloadAction::None
            } else {
                let n = preset
                    .moe_cpu_layers
                    .unwrap_or(total_moe_layers.max(1))
                    .max(1);
                MoeOffloadAction::FirstNLayers(n)
            }
        }
    };

    let (host_expert_bytes, resident_gpu_expert_bytes) = match action {
        MoeOffloadAction::None => (0, moe_weights_bytes),
        MoeOffloadAction::AllCpu => (moe_weights_bytes, 0),
        MoeOffloadAction::FirstNLayers(n) => {
            let frac = (f64::from(n) / f64::from(total_moe_layers.max(1))).clamp(0.0, 1.0);
            let host = ((moe_weights_bytes as f64) * frac) as u64;
            (host, moe_weights_bytes.saturating_sub(host))
        }
    };

    // Base GPU memory before adding the dynamic MoE LRU cache.
    let gpu_base = dense_weights_bytes
        .saturating_add(resident_gpu_expert_bytes)
        .saturating_add(kv_cache_bytes)
        .saturating_add(compute_overhead_bytes);

    let pin_mib = if !action.is_offloading() || cpu_only {
        0
    } else {
        preset.moe_pin_mib.unwrap_or(0)
    };

    let cache_mib = if !action.is_offloading() || cpu_only {
        0
    } else if let Some(explicit) = preset.moe_cache_mib {
        explicit
    } else if pin_mib > 0 {
        // When hot-expert pinning is configured and dynamic cache is left on Auto, keep dynamic
        // LRU off (0) so pure zero-sync pinning runs without per-token miss-upload overhead.
        // Set an explicit `moe_cache_mib` to combine pinning + dynamic LRU (hybrid mode).
        0
    } else if matches!(action, MoeOffloadAction::FirstNLayers(_)) {
        // Benchmark-validated on 19.8 GiB..45.2 GiB MoEs: static `-ncmoe` layer pinning with
        // native CPU evaluation for offloaded layers avoids small-cache miss thrashing on
        // high-expert-count (256-512E) models. Users can still set an explicit MiB override.
        0
    } else {
        // Full `-cmoe` (e.g. NVMe-streaming or very low VRAM ratio): size the LRU cache
        // conservatively so large vocab/SSM trunks never OOM on 16 GiB GPUs.
        let headroom = safe_vram_cache
            .saturating_sub(gpu_base)
            .saturating_sub(u64::from(pin_mib).saturating_mul(MIB));
        let conservative_cap = (headroom * 3) / 4;
        let useful_cap = if host_expert_bytes > 0 {
            ((host_expert_bytes as f64) * 0.85) as u64
        } else {
            conservative_cap
        };
        let target_bytes = conservative_cap.min(useful_cap);
        let raw_mib = target_bytes / MIB;
        if raw_mib < CACHE_GRANULARITY_MIB {
            0
        } else {
            let aligned = (raw_mib / CACHE_GRANULARITY_MIB) * CACHE_GRANULARITY_MIB;
            u32::try_from(aligned).unwrap_or(u32::MAX)
        }
    };

    // High-expert-count MoEs (>=64 experts) with a cache smaller than ~40% of offloaded experts
    // thrash PCIe uploads when cpu_share is 0 on discrete non-CUDA backends (Vulkan/ROCm).
    // Defaulting to 0.95 routes most misses to CPU while keeping the hottest working set in VRAM.
    // CUDA stays at 0.0 so in-graph fills remain active; Metal (Apple Silicon unified memory) has
    // zero PCIe copy overhead and runs uploaded experts faster on GPU at 0.0.
    let auto_cpu_share = if !matches!(backend, BackendPreference::Cuda | BackendPreference::Metal)
        && metadata.and_then(|m| m.expert_count).unwrap_or(0) >= 64
        && host_expert_bytes > 0
        && u64::from(cache_mib).saturating_mul(MIB).saturating_mul(5)
            < host_expert_bytes.saturating_mul(2)
    {
        0.95
    } else {
        0.0
    };
    let cpu_share = if cache_mib > 0 {
        preset
            .moe_cache_cpu_share
            .unwrap_or(auto_cpu_share)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Upstream llama.cpp auto-switches to Direct I/O when host-mapped experts exceed ~1.2x free RAM.
    let expected_direct_io = match preset.moe_direct_io {
        MoeDirectIoMode::ForceOn => action.is_offloading(),
        MoeDirectIoMode::ForceOff => false,
        MoeDirectIoMode::Auto => {
            action.is_offloading()
                && available_ram_bytes > 0
                && (host_expert_bytes as f64) > (available_ram_bytes as f64 * 1.2)
        }
    };

    let estimated_vram_bytes = if action.is_offloading() {
        gpu_base.saturating_add((u64::from(cache_mib) + u64::from(pin_mib)).saturating_mul(MIB))
    } else {
        total_required_bytes
    };

    MoePlan {
        is_moe,
        action,
        cache_mib,
        pin_mib,
        cpu_share,
        direct_io: preset.moe_direct_io,
        expected_direct_io,
        moe_weights_bytes,
        dense_weights_bytes,
        estimated_vram_bytes,
        host_expert_bytes,
    }
}

/// Estimates VRAM requirements and GPU fit from file size, optional GGUF metadata, load preset,
/// and available system VRAM + RAM.
pub fn estimate_vram_fit(
    weights_bytes: u64,
    metadata: Option<&GgufMetadata>,
    preset: &LoadPreset,
    available_vram_bytes: u64,
    available_ram_bytes: u64,
) -> VramEstimate {
    let file_bytes = weights_bytes;
    let weights_bytes = gpu_weight_bytes(file_bytes, metadata, preset);
    let (layers, kv_cache_bytes, compute_overhead_bytes) =
        compute_kv_and_overhead(weights_bytes, metadata, preset);
    let total_required_bytes = weights_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(compute_overhead_bytes);

    let backend_hint = if available_vram_bytes > 0 {
        BackendPreference::Auto
    } else {
        BackendPreference::Cpu
    };
    let moe_plan = if metadata.is_some_and(GgufMetadata::is_moe) {
        Some(resolve_moe_plan(
            file_bytes,
            metadata,
            preset,
            available_vram_bytes,
            available_ram_bytes,
            backend_hint,
        ))
    } else {
        None
    };

    // Leave a small 5% safety cushion on GPU VRAM so the desktop compositor doesn't starve.
    let safe_vram = (available_vram_bytes as f64 * 0.95) as u64;
    let safe_ram = (available_ram_bytes as f64 * 0.85) as u64;
    let combined = safe_vram.saturating_add(safe_ram);

    let (fit, recommended_gpu_layers) = if available_vram_bytes == 0 && available_ram_bytes == 0 {
        (VramFitLevel::Unknown, None)
    } else if available_vram_bytes > 0 && total_required_bytes <= safe_vram {
        (VramFitLevel::FullGpu, layers)
    } else if let Some(plan) = moe_plan.as_ref().filter(|p| p.action.is_offloading()) {
        // Dense trunk + KV + compute + GPU cache stays in VRAM/RAM; routed experts live in RAM or stream from NVMe.
        let dense_and_runtime = plan
            .dense_weights_bytes
            .saturating_add(kv_cache_bytes)
            .saturating_add(compute_overhead_bytes);
        if total_required_bytes <= combined && !plan.expected_direct_io {
            (VramFitLevel::PartialOffload, layers)
        } else if dense_and_runtime <= combined {
            (VramFitLevel::NvmeStreaming, layers)
        } else {
            (VramFitLevel::TooLarge, Some(0))
        }
    } else if total_required_bytes <= combined {
        let rec_layers = if available_vram_bytes > 0 {
            let total_l = layers.unwrap_or(32);
            let fixed = kv_cache_bytes.saturating_add(compute_overhead_bytes);
            if safe_vram > fixed && weights_bytes > 0 {
                let weight_budget = safe_vram - fixed;
                let ratio = (weight_budget as f64 / weights_bytes as f64).clamp(0.0, 1.0);
                Some(((f64::from(total_l) * ratio).floor() as u32).min(total_l))
            } else {
                Some(0)
            }
        } else {
            Some(0)
        };
        (VramFitLevel::PartialOffload, rec_layers)
    } else {
        (VramFitLevel::TooLarge, Some(0))
    };

    VramEstimate {
        weights_bytes,
        kv_cache_bytes,
        compute_overhead_bytes,
        total_required_bytes,
        available_vram_bytes,
        available_ram_bytes,
        fit,
        recommended_gpu_layers,
        total_layers: layers,
        moe_plan,
    }
}

/// Engine-aware VRAM estimate for any scanned [`LocalModel`] (LLM, Whisper STT, or Stable Diffusion).
///
/// Whisper and Stable Diffusion models have no LLM KV cache: Whisper reserves its model weights plus
/// ~256 MiB runtime buffers (or 0 VRAM when forced to CPU), while Stable Diffusion reserves model +
/// companion encoder weights (or diffusion weights only when `sd_offload_to_cpu` is enabled) plus a
/// 512 MiB–1 GiB latent/activation reserve.
pub fn estimate_model_vram(
    model: &LocalModel,
    preset: &LoadPreset,
    available_vram_bytes: u64,
    available_ram_bytes: u64,
) -> VramEstimate {
    match model.engine {
        ModelEngine::Onnx => {
            let prefers_gpu = model
                .onnx
                .as_ref()
                .is_some_and(crate::onnx::OnnxSpeechModel::prefers_gpu);
            let cpu_only = !prefers_gpu || preset.gpu_layers == Some(0);
            if cpu_only {
                // CPU-only ONNX model (tiny-voca, or GPU-capable model forced to CPU): 0 VRAM.
                let ram = model
                    .total_bytes
                    .saturating_mul(ONNX_RAM_FACTOR)
                    .saturating_mul(u64::from(preset.onnx_parallel()))
                    .max(ONNX_MIN_RAM);
                VramEstimate {
                    weights_bytes: 0,
                    kv_cache_bytes: 0,
                    compute_overhead_bytes: 0,
                    total_required_bytes: 0,
                    available_vram_bytes,
                    available_ram_bytes,
                    fit: if available_ram_bytes == 0 || ram <= available_ram_bytes {
                        VramFitLevel::FullGpu
                    } else {
                        VramFitLevel::TooLarge
                    },
                    recommended_gpu_layers: None,
                    total_layers: None,
                    moe_plan: None,
                }
            } else {
                // GPU-capable ONNX model (Kokoro, Parakeet TDT): weights + activations/arenas
                // (`total_bytes * 2 + 256 MiB`).
                let weights = model.total_bytes;
                let compute = model.total_bytes.saturating_add(256 * MIB);
                let total = weights.saturating_add(compute);
                let fit = if available_vram_bytes > 0 && total <= available_vram_bytes {
                    VramFitLevel::FullGpu
                } else if total <= available_vram_bytes.saturating_add(available_ram_bytes) {
                    VramFitLevel::PartialOffload
                } else {
                    VramFitLevel::TooLarge
                };
                VramEstimate {
                    weights_bytes: weights,
                    kv_cache_bytes: 0,
                    compute_overhead_bytes: compute,
                    total_required_bytes: total,
                    available_vram_bytes,
                    available_ram_bytes,
                    fit,
                    recommended_gpu_layers: None,
                    total_layers: None,
                    moe_plan: None,
                }
            }
        }
        ModelEngine::LlamaCpp => estimate_vram_fit(
            model.total_bytes,
            model.metadata.as_ref(),
            preset,
            available_vram_bytes,
            available_ram_bytes,
        ),
        ModelEngine::WhisperCpp => {
            let cpu_only = preset.gpu_layers == Some(0);
            let weights = if cpu_only { 0 } else { model.total_bytes };
            let compute = if cpu_only {
                0
            } else {
                (model.total_bytes * 35 / 100).max(256 * MIB)
            };
            let total = weights.saturating_add(compute);
            let fit = if cpu_only || (available_vram_bytes > 0 && total <= available_vram_bytes) {
                VramFitLevel::FullGpu
            } else if total <= available_vram_bytes.saturating_add(available_ram_bytes) {
                VramFitLevel::PartialOffload
            } else {
                VramFitLevel::TooLarge
            };
            VramEstimate {
                weights_bytes: weights,
                kv_cache_bytes: 0,
                compute_overhead_bytes: compute,
                total_required_bytes: total,
                available_vram_bytes,
                available_ram_bytes,
                fit,
                recommended_gpu_layers: None,
                total_layers: None,
                moe_plan: None,
            }
        }
        ModelEngine::StableDiffusionCpp => {
            let companion_bytes = model.sd_components.as_ref().map_or(0, |c| c.total_bytes);
            let weights = if preset.sd_offload_to_cpu {
                model.total_bytes.saturating_add(companion_bytes / 3)
            } else {
                model.total_bytes.saturating_add(companion_bytes)
            };
            let compute = if preset.sd_vae_tiling {
                1024 * MIB
            } else {
                1536 * MIB
            };
            let total = weights.saturating_add(compute);
            let fit = if available_vram_bytes > 0 && total <= available_vram_bytes {
                VramFitLevel::FullGpu
            } else if total <= available_vram_bytes.saturating_add(available_ram_bytes) {
                VramFitLevel::PartialOffload
            } else {
                VramFitLevel::TooLarge
            };
            VramEstimate {
                weights_bytes: weights,
                kv_cache_bytes: 0,
                compute_overhead_bytes: compute,
                total_required_bytes: total,
                available_vram_bytes,
                available_ram_bytes,
                fit,
                recommended_gpu_layers: None,
                total_layers: None,
                moe_plan: None,
            }
        }
        ModelEngine::Mlx => {
            let weights = model.total_bytes;
            let ctx = u64::from(preset.context_length.max(512));
            let kv_bpe = match preset.mlx_kv_bits {
                Some(bits) if (1..=16).contains(&bits) => f64::from(bits) / 8.0 * 1.1,
                _ => 2.0,
            };
            let (total_layers, kv_cache_bytes) = if let Some(meta) = model.metadata.as_ref()
                && let (Some(layers), Some(embed), Some(heads)) = (
                    meta.block_count,
                    meta.embedding_length,
                    meta.attention_head_count,
                ) {
                let heads = heads.max(1);
                let kv_heads = meta.attention_head_count_kv.unwrap_or(heads).max(1);
                let head_dim = (embed / heads).max(32);
                let bytes = (f64::from(layers)
                    * f64::from(kv_heads)
                    * 2.0
                    * f64::from(head_dim)
                    * kv_bpe
                    * ctx as f64) as u64;
                (Some(layers), bytes.max(16 * MIB))
            } else {
                let scale = ctx as f64 / 8192.0;
                let est = ((weights as f64) * 0.12 * scale * (kv_bpe / 2.0)) as u64;
                (model.block_count(), est.max(64 * MIB))
            };
            let cache_headroom = preset
                .mlx_cache_limit_mib
                .map(|m| u64::from(m).saturating_mul(MIB))
                .unwrap_or(512 * MIB);
            let compute_overhead_bytes = (weights * 15 / 100).max(cache_headroom);
            let total = weights
                .saturating_add(kv_cache_bytes)
                .saturating_add(compute_overhead_bytes);
            let fit = if available_vram_bytes == 0 {
                VramFitLevel::Unknown
            } else if total <= (available_vram_bytes as f64 * 0.95) as u64 {
                VramFitLevel::FullGpu
            } else {
                VramFitLevel::TooLarge
            };
            VramEstimate {
                weights_bytes: weights,
                kv_cache_bytes,
                compute_overhead_bytes,
                total_required_bytes: total,
                available_vram_bytes,
                available_ram_bytes,
                fit,
                recommended_gpu_layers: None,
                total_layers,
                moe_plan: None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_moe_meta(blocks: u32, experts: u32) -> GgufMetadata {
        GgufMetadata {
            version: 3,
            tensor_count: 911,
            kv_count: 70,
            architecture: Some("qwen4exp".into()),
            name: Some("Qwen4-35B-A3B".into()),
            author: None,
            file_type: Some(24),
            quant_label: Some("IQ1_S".into()),
            block_count: Some(blocks),
            context_length: Some(1_048_576),
            embedding_length: Some(2048),
            attention_head_count: Some(16),
            attention_head_count_kv: Some(2),
            feed_forward_length: None,
            attention_key_length: Some(256),
            attention_value_length: Some(256),
            expert_count: Some(experts),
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
        }
    }

    fn kv_only(meta: &GgufMetadata, preset: &LoadPreset) -> u64 {
        compute_kv_and_overhead(0, Some(meta), preset).1
    }

    #[test]
    fn kv_cache_follows_the_real_attention_layout() {
        let mut preset = LoadPreset {
            context_length: 131_072,
            ..LoadPreset::default()
        };
        let dense = synthetic_moe_meta(40, 128);
        let full = kv_only(&dense, &preset);

        // The context is shared by all slots: more slots must not multiply the cache.
        preset.parallel_slots = Some(4);
        assert_eq!(kv_only(&dense, &preset) / (16 * MIB), full / (16 * MIB));
        preset.parallel_slots = Some(1);

        // Hybrid: one attention layer in four.
        let mut hybrid = dense.clone();
        hybrid.full_attention_interval = Some(4);
        let h = kv_only(&hybrid, &preset);
        assert!(h < full / 3 && h > full / 5, "hybrid {h} vs {full}");

        // Gemma-style sliding window: 5 of 6 layers keep only 1024 tokens.
        let mut swa = dense.clone();
        swa.architecture = Some("gemma3".into());
        swa.sliding_window = Some(1024);
        let s = kv_only(&swa, &preset);
        assert!(s < full / 5, "sliding window {s} vs {full}");

        // MLA caches one compressed latent per layer instead of per-head keys and values.
        let mut mla = dense.clone();
        mla.kv_lora_rank = Some(512);
        mla.rope_dimension_count = Some(64);
        let m = kv_only(&mla, &preset);
        let expected = 40.0 * 131_072.0 * 576.0 * preset.kv_cache_k.bytes_per_element();
        assert!((m as f64 - expected).abs() / expected < 0.01, "mla {m}");
    }

    #[test]
    fn ncmoe_split_gives_light_layers_to_the_first_gpu() {
        let gib = 1024 * 1024 * 1024u64;
        let mut meta = synthetic_moe_meta(12, 8);
        meta.tensor_summary = Some(crate::gguf::TensorSummary {
            complete: true,
            layers: vec![
                crate::gguf::LayerBytes {
                    dense: gib / 2,
                    experts: 3 * gib
                };
                12
            ],
            ..crate::gguf::TensorSummary::default()
        });
        // Experts of the first 6 layers stay on the CPU: 6 × 0.5 GiB + 6 × 3.5 GiB = 24 GiB.
        let split = moe_layer_split(Some(&meta), 6, &[24 * gib, 24 * gib, 24 * gib]).unwrap();
        assert_eq!(split.iter().sum::<u32>(), 12);
        assert!(
            split[0] > split[2],
            "first GPU takes the light layers: {split:?}"
        );
        assert_eq!(moe_layer_split(Some(&meta), 6, &[24 * gib]), None);
    }

    #[test]
    fn weights_exclude_host_embeddings_and_cpu_pinned_tensors() {
        let gib = 1024 * 1024 * 1024u64;
        let mut meta = synthetic_moe_meta(2, 8);
        meta.tensors = vec![
            crate::gguf::TensorInfo {
                name: "token_embd.weight".into(),
                bytes: gib,
                elements: 1,
            },
            crate::gguf::TensorInfo {
                name: "per_layer_token_embd.weight".into(),
                bytes: 3 * gib,
                elements: 1,
            },
            crate::gguf::TensorInfo {
                name: "blk.0.ffn_up_exps.weight".into(),
                bytes: 4 * gib,
                elements: 1,
            },
            crate::gguf::TensorInfo {
                name: "blk.1.attn_q.weight".into(),
                bytes: gib,
                elements: 1,
            },
        ];
        meta.tensor_summary = Some(crate::gguf::TensorSummary {
            complete: true,
            total_bytes: 9 * gib,
            elements: 4,
            token_embd_bytes: gib,
            layers: Vec::new(),
        });
        let mut preset = LoadPreset::default();
        assert_eq!(gpu_weight_bytes(99 * gib, Some(&meta), &preset), 8 * gib);
        preset.extra_args = vec!["-ot".into(), r"per_layer_token_embd\.weight=CPU".into()];
        assert_eq!(gpu_weight_bytes(99 * gib, Some(&meta), &preset), 5 * gib);
        preset.extra_args = vec![r"--override-tensor=blk\.0\..*_exps=CPU,attn_q=CUDA0".into()];
        assert_eq!(cpu_pinned_bytes(Some(&meta), &preset), 4 * gib);
        // Split files list only part of their tensors: fall back to the file size.
        meta.tensor_summary.as_mut().unwrap().complete = false;
        preset.extra_args.clear();
        assert_eq!(gpu_weight_bytes(99 * gib, Some(&meta), &preset), 99 * gib);
    }

    #[test]
    fn classifies_full_partial_and_too_large() {
        let preset = LoadPreset::default();
        let gib = 1024 * 1024 * 1024u64;

        let full = estimate_vram_fit(5 * gib, None, &preset, 16 * gib, 32 * gib);
        assert_eq!(full.fit, VramFitLevel::FullGpu);

        let partial = estimate_vram_fit(18 * gib, None, &preset, 16 * gib, 32 * gib);
        assert_eq!(partial.fit, VramFitLevel::PartialOffload);
        assert!(partial.recommended_gpu_layers.unwrap_or(0) > 0);

        let huge = estimate_vram_fit(70 * gib, None, &preset, 16 * gib, 32 * gib);
        assert_eq!(huge.fit, VramFitLevel::TooLarge);
    }

    #[test]
    fn auto_sizes_moe_cache_for_oversized_moe_in_ram() {
        let preset = LoadPreset::default();
        let gib = 1024 * 1024 * 1024u64;
        let meta = synthetic_moe_meta(41, 256);

        // 20 GiB MoE on 16 GiB GPU + 48 GiB RAM: pins maximum whole MoE layers statically in VRAM
        // via `-ncmoe` (cache 0 by default to avoid small-cache thrashing on high-expert MoEs).
        let est = estimate_vram_fit(20 * gib, Some(&meta), &preset, 16 * gib, 48 * gib);
        assert_eq!(est.fit, VramFitLevel::PartialOffload);
        let plan = est.moe_plan.expect("moe plan");
        match plan.action {
            MoeOffloadAction::FirstNLayers(n) => {
                assert!((10..=22).contains(&n), "ncmoe={n}");
            }
            other => panic!("expected FirstNLayers for RAM-resident partial MoE, got {other:?}"),
        }
        assert_eq!(plan.cache_mib, 0);
        assert!(!plan.expected_direct_io);
    }

    #[test]
    fn classifies_huge_moe_exceeding_ram_as_nvme_streaming() {
        let preset = LoadPreset::default();
        let gib = 1024 * 1024 * 1024u64;
        let meta = synthetic_moe_meta(64, 256);

        // 180 GiB MoE on 16 GiB GPU + 32 GiB RAM: dense trunk (~18 GiB) fits, experts stream from NVMe.
        let est = estimate_vram_fit(180 * gib, Some(&meta), &preset, 16 * gib, 32 * gib);
        assert_eq!(est.fit, VramFitLevel::NvmeStreaming);
        let plan = est.moe_plan.expect("moe plan");
        assert_eq!(plan.action, MoeOffloadAction::AllCpu);
        assert!(plan.expected_direct_io);
    }

    #[test]
    fn does_not_offload_moe_when_it_fits_in_vram() {
        let preset = LoadPreset::default();
        let gib = 1024 * 1024 * 1024u64;
        let meta = synthetic_moe_meta(41, 256);

        let est = estimate_vram_fit(10 * gib, Some(&meta), &preset, 16 * gib, 48 * gib);
        assert_eq!(est.fit, VramFitLevel::FullGpu);
        let plan = est.moe_plan.expect("moe plan");
        assert_eq!(plan.action, MoeOffloadAction::None);
        assert_eq!(plan.cache_mib, 0);
        assert_eq!(plan.pin_mib, 0);
    }

    #[test]
    fn moe_pin_reserves_vram_and_auto_cpu_share_protects_small_caches() {
        let gib = 1024 * 1024 * 1024u64;
        let meta = synthetic_moe_meta(48, 512);

        // Pure pinning (`moe_pin_mib` set, `moe_cache_mib` Auto): keeps cache=0 and counts pin VRAM.
        let pin_preset = LoadPreset {
            moe_offload: MoeOffloadMode::AllCpu,
            moe_pin_mib: Some(6144),
            ..Default::default()
        };
        let pin_plan = resolve_moe_plan(
            45 * gib,
            Some(&meta),
            &pin_preset,
            16 * gib,
            48 * gib,
            BackendPreference::Vulkan,
        );
        assert_eq!(pin_plan.pin_mib, 6144);
        assert_eq!(pin_plan.cache_mib, 0);

        // Small LRU cache on 512-expert MoE: auto cpu_share=0.95 on Vulkan, 0.0 on CUDA.
        let cache_preset = LoadPreset {
            moe_offload: MoeOffloadMode::AllCpu,
            moe_cache_mib: Some(8192),
            ..Default::default()
        };
        let vk_plan = resolve_moe_plan(
            45 * gib,
            Some(&meta),
            &cache_preset,
            16 * gib,
            48 * gib,
            BackendPreference::Vulkan,
        );
        assert!((vk_plan.cpu_share - 0.95).abs() < 0.001);
        let cuda_plan = resolve_moe_plan(
            45 * gib,
            Some(&meta),
            &cache_preset,
            16 * gib,
            48 * gib,
            BackendPreference::Cuda,
        );
        assert_eq!(cuda_plan.cpu_share, 0.0);
        let metal_plan = resolve_moe_plan(
            45 * gib,
            Some(&meta),
            &cache_preset,
            24 * gib,
            32 * gib,
            BackendPreference::Metal,
        );
        assert_eq!(metal_plan.cpu_share, 0.0);
    }
}
