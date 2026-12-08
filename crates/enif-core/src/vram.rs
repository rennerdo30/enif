use serde::{Deserialize, Serialize};

use crate::config::LoadPreset;
use crate::gguf::GgufMetadata;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramFitLevel {
    /// Model weights, KV cache, and compute buffers fit completely inside available GPU VRAM.
    FullGpu,
    /// Model exceeds GPU VRAM but fits in combined VRAM + system RAM via partial layer offload.
    PartialOffload,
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
            Self::TooLarge => "Too Large",
            Self::Unknown => "Unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    let ctx = u64::from(preset.context_length.max(512));
    let parallel = u64::from(preset.parallel_slots.max(1));

    let (layers, kv_cache_bytes) = if let Some(meta) = metadata {
        let layers = meta.block_count.unwrap_or(32);
        let embed = meta.embedding_length.unwrap_or(4096);
        let heads = meta.attention_head_count.unwrap_or(32).max(1);
        let kv_heads = meta.attention_head_count_kv.unwrap_or(heads).max(1);
        let head_dim = (embed / heads).max(64);
        let k_bpe = preset.kv_cache_k.bytes_per_element();
        let v_bpe = preset.kv_cache_v.bytes_per_element();
        let kv_bytes = ((f64::from(layers)
            * (ctx as f64)
            * (parallel as f64)
            * f64::from(kv_heads)
            * f64::from(head_dim)
            * (k_bpe + v_bpe)) as u64)
            .max(16 * 1024 * 1024);
        (Some(layers), kv_bytes)
    } else {
        // Pre-download fallback when only file size is known (~12% of weights at 8K ctx, scaled linearly).
        let scale = (ctx as f64 / 8192.0) * (parallel as f64);
        let kv_factor =
            (preset.kv_cache_k.bytes_per_element() + preset.kv_cache_v.bytes_per_element()) / 4.0;
        let est = ((weights_bytes as f64) * 0.12 * scale * kv_factor) as u64;
        (None, est.max(64 * 1024 * 1024))
    };

    // Runtime & compute graph reserve (~384 MiB base + ~4% weights for scratch activations).
    let compute_overhead_bytes = (384 * 1024 * 1024) + (weights_bytes / 25);
    let total_required_bytes = weights_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(compute_overhead_bytes);

    // Leave a small 5% safety cushion on GPU VRAM so the desktop compositor doesn't starve.
    let safe_vram = (available_vram_bytes as f64 * 0.95) as u64;
    let safe_ram = (available_ram_bytes as f64 * 0.85) as u64;
    let combined = safe_vram.saturating_add(safe_ram);

    let (fit, recommended_gpu_layers) = if available_vram_bytes == 0 && available_ram_bytes == 0 {
        (VramFitLevel::Unknown, None)
    } else if available_vram_bytes > 0 && total_required_bytes <= safe_vram {
        (VramFitLevel::FullGpu, layers)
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
