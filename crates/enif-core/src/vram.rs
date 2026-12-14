use serde::{Deserialize, Serialize};

use crate::config::{BackendPreference, LoadPreset, MoeDirectIoMode, MoeOffloadMode};
use crate::gguf::GgufMetadata;

const MIB: u64 = 1024 * 1024;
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
    let parallel = u64::from(preset.parallel_slots.max(1));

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
        // Only layers with attention keep a KV cache (hybrid models skip their recurrent layers).
        let per_token =
            meta.kv_head_layers() as f64 * (f64::from(k_dim) * k_bpe + f64::from(v_dim) * v_bpe);
        let kv_bytes = ((ctx as f64) * (parallel as f64) * per_token) as u64;
        let kv_bytes = kv_bytes.max(16 * MIB);
        (Some(layers), kv_bytes)
    } else {
        // Pre-download fallback when only file size is known (~12% of weights at 8K ctx, scaled linearly).
        let scale = (ctx as f64 / 8192.0) * (parallel as f64);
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
    let (_, kv_cache_bytes, compute_overhead_bytes) =
        compute_kv_and_overhead(weights_bytes, metadata, preset);
    let is_moe = metadata.is_some_and(GgufMetadata::is_moe);
    let moe_frac = metadata.map_or(0.0, GgufMetadata::estimated_moe_weight_fraction);
    let moe_weights_bytes = ((weights_bytes as f64) * moe_frac) as u64;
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
                // via `-ncmoe` (reserving explicit cache only if the user requested one).
                let cache_reserve = preset
                    .moe_cache_mib
                    .map(|m| u64::from(m).saturating_mul(MIB))
                    .unwrap_or(0);
                let static_budget = total_vram_headroom.saturating_sub(cache_reserve);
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

    let cache_mib = if !action.is_offloading() || cpu_only {
        0
    } else if let Some(explicit) = preset.moe_cache_mib {
        explicit
    } else if matches!(action, MoeOffloadAction::FirstNLayers(_)) {
        // Benchmark-validated on 19.8 GiB..45.2 GiB MoEs: static `-ncmoe` layer pinning with
        // native CPU evaluation for offloaded layers avoids small-cache miss thrashing on
        // high-expert-count (256-512E) models. Users can still set an explicit MiB override.
        0
    } else {
        // Full `-cmoe` (e.g. NVMe-streaming or very low VRAM ratio): size the LRU cache
        // conservatively so large vocab/SSM trunks never OOM on 16 GiB GPUs.
        let headroom = safe_vram_cache.saturating_sub(gpu_base);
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

    let cpu_share = if cache_mib > 0 {
        preset.moe_cache_cpu_share.unwrap_or(0.0).clamp(0.0, 1.0)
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
        gpu_base.saturating_add(u64::from(cache_mib).saturating_mul(MIB))
    } else {
        total_required_bytes
    };

    MoePlan {
        is_moe,
        action,
        cache_mib,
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
            weights_bytes,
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
            supports_vision: false,
            has_chat_template: true,
            split_count: Some(2),
            split_index: Some(0),
            full_attention_interval: None,
            kv_heads_per_layer: None,
        }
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
    }
}
