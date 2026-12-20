use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::config::LoadPreset;
use crate::gguf::bits_per_weight;
use crate::models::{LocalModel, format_bytes};
use crate::vram::{VramFitLevel, estimate_vram_fit};

/// Fixed scratch headroom reserved for temporary buffers and filesystem overhead.
const SCRATCH_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// Common GGUF quantization presets offered in UI and CLI selectors.
pub const SUPPORTED_GGUF_QUANTS: &[&str] = &[
    "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "IQ4_XS", "IQ4_NL", "Q3_K_M", "Q3_K_L",
    "IQ3_M", "IQ3_XS", "Q2_K", "IQ2_M", "IQ2_XS",
];

/// Strict allow-list of quantization type names accepted by `llama-quantize` (case-insensitive).
const ALLOWED_LLAMA_QUANT_TYPES: &[&str] = &[
    "F32", "F16", "BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q5_1", "Q4_K_M", "Q4_K_S",
    "Q4_0", "Q4_1", "IQ4_XS", "IQ4_NL", "Q3_K_M", "Q3_K_S", "Q3_K_L", "IQ3_M", "IQ3_S", "IQ3_XS",
    "IQ3_XXS", "Q2_K", "Q2_K_S", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_S", "IQ1_M", "TQ1_0",
    "TQ2_0",
];

/// Quality-descending sweep used by [`QuantRecipe::FitServer`].
const FIT_SERVER_SWEEP: &[&str] = &[
    "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_XS", "Q2_K",
];

const MOE_DYNAMIC_KEEP_QUANT: &str = "q6_k";

/// Supported model conversion and quantization pipelines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConversionKind {
    QuantizeGguf,
    SafetensorsToGguf,
    SafetensorsToMlx,
}

/// High-level quantization strategy controlling target selection and per-tensor overrides.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantRecipe {
    #[default]
    FitServer,
    Standard,
    SmartMoeDynamic,
    Custom,
}

/// Intermediate output tensor type when converting Safetensors checkpoints to GGUF.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SafetensorsOutType {
    #[default]
    Q8_0,
    Bf16,
    F16,
    F32,
}

impl SafetensorsOutType {
    pub fn cli_value(&self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    pub fn bits_per_weight(&self) -> f64 {
        match self {
            Self::Q8_0 => 8.5,
            Self::Bf16 => 16.0,
            Self::F16 => 16.0,
            Self::F32 => 32.0,
        }
    }
}

/// Source location of a Safetensors model checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SafetensorsSource {
    HuggingFace {
        repo_id: String,
        #[serde(default)]
        revision: Option<String>,
    },
    LocalDir {
        path: PathBuf,
    },
}

/// Optional importance-matrix calibration settings for `llama-imatrix`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ImatrixConfig {
    pub enabled: bool,
    pub calibration_text: Option<String>,
    pub calibration_file: Option<PathBuf>,
    pub chunks: Option<u32>,
    pub ctx_size: Option<u32>,
}

/// A single `llama-quantize --tensor-type <pattern>=<quant_type>` rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorTypeOverride {
    pub pattern: String,
    pub quant_type: String,
}

fn default_true() -> bool {
    true
}

/// Quantization parameters for converting Safetensors checkpoints to MLX format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MlxQuantConfig {
    /// When `false`, writes unquantized FP16/BF16/FP32 MLX weights (omits `-q`).
    #[serde(default = "default_true")]
    pub quantize: bool,
    pub bits: u8,
    pub group_size: u32,
    pub dtype: Option<String>,
    /// Optional quantization mode (`affine`, `mxfp4`, `nvfp4`, `mxfp8`).
    pub q_mode: Option<String>,
    /// Optional mixed-precision predicate (`mixed_2_6`, `mixed_3_4`, `mixed_3_6`, `mixed_4_6`).
    pub quant_predicate: Option<String>,
    /// Pass `--trust-remote-code` to `mlx_lm.convert`.
    pub trust_remote_code: bool,
}

impl Default for MlxQuantConfig {
    fn default() -> Self {
        Self {
            quantize: true,
            bits: 4,
            group_size: 64,
            dtype: None,
            q_mode: None,
            quant_predicate: None,
            trust_remote_code: false,
        }
    }
}

impl MlxQuantConfig {
    /// Validates bit width, group size, quantization mode/predicate, and optional floating-point dtype.
    pub fn validate(&self) -> Result<(), String> {
        if self.quantize {
            if !matches!(self.bits, 2 | 3 | 4 | 6 | 8) {
                return Err(format!(
                    "Unsupported MLX bits value {} (expected 2, 3, 4, 6, or 8)",
                    self.bits
                ));
            }
            if !matches!(self.group_size, 32 | 64 | 128) {
                return Err(format!(
                    "Unsupported MLX group_size {} (expected 32, 64, or 128)",
                    self.group_size
                ));
            }
            if let Some(mode) = &self.q_mode {
                let valid = matches!(
                    mode.to_ascii_lowercase().as_str(),
                    "affine" | "mxfp4" | "nvfp4" | "mxfp8"
                );
                if !valid {
                    return Err(format!(
                        "Unsupported MLX q_mode '{mode}' (expected affine, mxfp4, nvfp4, or mxfp8)"
                    ));
                }
            }
            if let Some(pred) = &self.quant_predicate {
                let valid = matches!(
                    pred.to_ascii_lowercase().as_str(),
                    "mixed_2_6" | "mixed_3_4" | "mixed_3_6" | "mixed_4_6"
                );
                if !valid {
                    return Err(format!(
                        "Unsupported MLX quant_predicate '{pred}' (expected mixed_2_6, mixed_3_4, mixed_3_6, or mixed_4_6)"
                    ));
                }
            }
        }
        if let Some(dtype) = &self.dtype {
            let valid = matches!(
                dtype.to_ascii_lowercase().as_str(),
                "float16" | "bfloat16" | "float32"
            );
            if !valid {
                return Err(format!(
                    "Unsupported MLX dtype '{dtype}' (expected float16, bfloat16, or float32)"
                ));
            }
        }
        Ok(())
    }
}

/// Pre-flight conversion estimate including target quant, scratch disk needs, fit, and warnings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantPlanEstimate {
    pub recommended_quant: String,
    pub recipe: QuantRecipe,
    pub estimated_output_bytes: u64,
    pub estimated_peak_scratch_bytes: u64,
    pub available_disk_bytes: Option<u64>,
    pub disk_space_ok: bool,
    pub estimated_fit: VramFitLevel,
    pub source_is_lossy: bool,
    pub warnings: Vec<String>,
    pub tensor_type_rules: Vec<TensorTypeOverride>,
}

/// Returns `true` if `quant` matches a known `llama-quantize` type (case-insensitive).
pub fn is_valid_gguf_quant(quant: &str) -> bool {
    !quant.is_empty()
        && ALLOWED_LLAMA_QUANT_TYPES
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(quant))
}

/// Returns `true` if `pattern` is a safe regex pattern for `--tensor-type <pattern>=<type>`.
pub fn is_valid_tensor_pattern(pattern: &str) -> bool {
    if pattern.is_empty() || pattern.len() > 128 || pattern.starts_with('-') {
        return false;
    }
    pattern.chars().all(|c| {
        c.is_ascii_alphanumeric()
            || matches!(
                c,
                '_' | '-'
                    | '.'
                    | '\\'
                    | '*'
                    | '+'
                    | '?'
                    | '^'
                    | '$'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '|'
                    | ':'
            )
    })
}

/// Returns `true` when `quant` represents a lossy quantization (lower than `Q8_0`).
pub fn is_lossy_quant(quant: Option<&str>) -> bool {
    let Some(q) = quant.map(str::trim).filter(|q| !q.is_empty()) else {
        return false;
    };
    let upper = q.to_ascii_uppercase();
    !(upper.starts_with("F32")
        || upper.starts_with("F16")
        || upper.starts_with("BF16")
        || upper.starts_with("Q8_0"))
}

fn is_below_q6_k(quant: &str) -> bool {
    bits_per_weight(quant) < 6.0
}

fn source_bits_per_weight(source_quant: Option<&str>) -> f64 {
    let Some(q) = source_quant.map(str::trim).filter(|q| !q.is_empty()) else {
        return 16.0;
    };
    if is_valid_gguf_quant(q) {
        return bits_per_weight(q);
    }
    let upper = q.to_ascii_uppercase();
    if upper.starts_with("F32")
        || upper.starts_with("F16")
        || upper.starts_with("BF16")
        || upper.starts_with("Q8")
        || upper.starts_with("Q6")
        || upper.starts_with("Q5")
        || upper.starts_with("Q4")
        || upper.starts_with("IQ4")
        || upper.starts_with("Q3")
        || upper.starts_with("IQ3")
        || upper.starts_with("Q2")
        || upper.starts_with("IQ2")
        || upper.starts_with("IQ1")
        || upper.starts_with("TQ1")
        || upper.starts_with("TQ2")
    {
        bits_per_weight(&upper)
    } else {
        16.0
    }
}

/// Produces `--tensor-type` overrides that keep sensitive non-routed MoE tensors at `q6_k`
/// while quantizing routed experts to `target_quant`.
///
/// Returns an empty list when `target_quant` is already `Q6_K` or higher precision.
pub fn moe_dynamic_tensor_rules(target_quant: &str) -> Vec<TensorTypeOverride> {
    if !is_below_q6_k(target_quant) {
        return Vec::new();
    }
    let exp_type = target_quant.to_ascii_lowercase();
    vec![
        TensorTypeOverride {
            pattern: r"token_embd\.weight".to_string(),
            quant_type: MOE_DYNAMIC_KEEP_QUANT.to_string(),
        },
        TensorTypeOverride {
            pattern: r"output\.weight".to_string(),
            quant_type: MOE_DYNAMIC_KEEP_QUANT.to_string(),
        },
        TensorTypeOverride {
            pattern: r"attn_.*".to_string(),
            quant_type: MOE_DYNAMIC_KEEP_QUANT.to_string(),
        },
        TensorTypeOverride {
            pattern: r"ffn_.*_shexp\.weight".to_string(),
            quant_type: MOE_DYNAMIC_KEEP_QUANT.to_string(),
        },
        TensorTypeOverride {
            pattern: r"ffn_.*_exps\.weight".to_string(),
            quant_type: exp_type,
        },
    ]
}

/// Estimates output size in bytes after quantizing from `source_quant` to `target_quant`.
pub fn estimate_quantized_bytes(
    source_bytes: u64,
    source_quant: Option<&str>,
    target_quant: &str,
    is_moe: bool,
    recipe: QuantRecipe,
) -> u64 {
    if source_bytes == 0 {
        return 0;
    }
    let src_bpw = source_bits_per_weight(source_quant).max(1.0);
    let dst_bpw = bits_per_weight(target_quant);
    let mut est = (source_bytes as f64) * (dst_bpw / src_bpw);
    if is_moe
        && matches!(
            recipe,
            QuantRecipe::SmartMoeDynamic | QuantRecipe::FitServer
        )
        && is_below_q6_k(target_quant)
    {
        // Account for embeddings, attention, and shared experts retained at Q6_K.
        est *= 1.08;
    }
    (est.round() as u64).max(1)
}

fn disk_space_warning(free: u64, required: u64) -> String {
    format!(
        "Insufficient free disk space: need about {}, only {} available",
        format_bytes(required),
        format_bytes(free)
    )
}

fn resolve_requested_quant(
    requested_quant: Option<&str>,
    default_quant: &str,
    warnings: &mut Vec<String>,
) -> String {
    match requested_quant.map(str::trim).filter(|q| !q.is_empty()) {
        Some(q) if is_valid_gguf_quant(q) => q.to_ascii_uppercase(),
        Some(q) => {
            warnings.push(format!(
                "Invalid quantization target '{q}'; falling back to {default_quant}"
            ));
            default_quant.to_string()
        }
        None => default_quant.to_string(),
    }
}

/// Plans a GGUF-to-GGUF quantization run for a scanned local model and target hardware budget.
#[allow(clippy::too_many_arguments)]
pub fn plan_gguf_quant(
    model: &LocalModel,
    preset: &LoadPreset,
    recipe: QuantRecipe,
    requested_quant: Option<&str>,
    custom_rules: &[TensorTypeOverride],
    vram_bytes: u64,
    ram_bytes: u64,
    available_disk_bytes: Option<u64>,
) -> QuantPlanEstimate {
    let source_quant = model.quant.as_deref().or_else(|| {
        model
            .metadata
            .as_ref()
            .and_then(|m| m.quant_label.as_deref())
    });
    let source_is_lossy = is_lossy_quant(source_quant);
    let is_moe = model.is_moe();
    let mut warnings = Vec::new();

    // Clear the pre-quantization tensor table on a temporary copy so `estimate_vram_fit`
    // evaluates the hypothetical quantized byte size rather than the original file's tensors.
    let scaled_meta = model.metadata.as_ref().and_then(|meta| {
        if meta.tensor_summary.is_some() || !meta.tensors.is_empty() {
            let mut copy = meta.clone();
            copy.tensor_summary = None;
            copy.tensors.clear();
            Some(copy)
        } else {
            None
        }
    });
    let fit_meta = scaled_meta.as_ref().or(model.metadata.as_ref());

    let (recommended_quant, tensor_type_rules) = match recipe {
        QuantRecipe::FitServer => {
            let mut best_partial: Option<&'static str> = None;
            let mut best_full: Option<&'static str> = None;

            for &candidate in FIT_SERVER_SWEEP {
                let est_bytes = estimate_quantized_bytes(
                    model.total_bytes,
                    source_quant,
                    candidate,
                    is_moe,
                    QuantRecipe::FitServer,
                );
                let fit = estimate_vram_fit(est_bytes, fit_meta, preset, vram_bytes, ram_bytes).fit;
                if fit == VramFitLevel::FullGpu {
                    best_full = Some(candidate);
                    break;
                }
                if fit == VramFitLevel::PartialOffload && best_partial.is_none() {
                    best_partial = Some(candidate);
                }
            }

            let chosen = best_full.or(best_partial).unwrap_or("IQ4_XS").to_string();
            let rules = if is_moe && is_below_q6_k(&chosen) {
                moe_dynamic_tensor_rules(&chosen)
            } else {
                Vec::new()
            };
            (chosen, rules)
        }
        QuantRecipe::Standard => {
            let chosen = resolve_requested_quant(requested_quant, "Q4_K_M", &mut warnings);
            (chosen, Vec::new())
        }
        QuantRecipe::SmartMoeDynamic => {
            let chosen = resolve_requested_quant(requested_quant, "IQ4_XS", &mut warnings);
            let rules = if is_moe {
                moe_dynamic_tensor_rules(&chosen)
            } else {
                warnings.push(
                    "Model is dense (not MoE); standard quantization will be used".to_string(),
                );
                Vec::new()
            };
            (chosen, rules)
        }
        QuantRecipe::Custom => {
            let chosen = resolve_requested_quant(requested_quant, "Q4_K_M", &mut warnings);
            (chosen, custom_rules.to_vec())
        }
    };

    let estimated_output_bytes = estimate_quantized_bytes(
        model.total_bytes,
        source_quant,
        &recommended_quant,
        is_moe,
        recipe,
    );
    let estimated_fit = estimate_vram_fit(
        estimated_output_bytes,
        fit_meta,
        preset,
        vram_bytes,
        ram_bytes,
    )
    .fit;
    let estimated_peak_scratch_bytes =
        estimated_output_bytes.saturating_add(SCRATCH_HEADROOM_BYTES);
    let disk_space_ok =
        available_disk_bytes.is_none_or(|free| free >= estimated_peak_scratch_bytes);

    if source_is_lossy {
        warnings.push(
            "Source model is already lossy-quantized; requantizing will reduce quality".to_string(),
        );
    }
    if let Some(free) = available_disk_bytes
        && !disk_space_ok
    {
        warnings.push(disk_space_warning(free, estimated_peak_scratch_bytes));
    }

    QuantPlanEstimate {
        recommended_quant,
        recipe,
        estimated_output_bytes,
        estimated_peak_scratch_bytes,
        available_disk_bytes,
        disk_space_ok,
        estimated_fit,
        source_is_lossy,
        warnings,
        tensor_type_rules,
    }
}

/// Estimates output size, peak scratch disk space, and warnings for Safetensors conversions.
#[allow(clippy::too_many_arguments)]
pub fn estimate_safetensors_plan(
    source_bytes: u64,
    kind: ConversionKind,
    out_type: SafetensorsOutType,
    quant: Option<&str>,
    recipe: QuantRecipe,
    mlx: Option<&MlxQuantConfig>,
    is_remote_hf: bool,
    available_disk_bytes: Option<u64>,
) -> QuantPlanEstimate {
    let mut warnings = Vec::new();
    let hf_download_bytes = if is_remote_hf { source_bytes } else { 0 };
    let mut tensor_type_rules = Vec::new();

    let (recommended_quant, estimated_output_bytes, estimated_peak_scratch_bytes) = match kind {
        ConversionKind::SafetensorsToGguf => {
            let intermediate_bytes = estimate_quantized_bytes(
                source_bytes,
                Some("BF16"),
                out_type.cli_value(),
                false,
                QuantRecipe::Standard,
            );
            if quant.is_some_and(|q| !q.trim().is_empty()) {
                let target = resolve_requested_quant(quant, "Q4_K_M", &mut warnings);
                let out_bytes =
                    estimate_quantized_bytes(source_bytes, Some("BF16"), &target, false, recipe);
                if recipe == QuantRecipe::SmartMoeDynamic {
                    tensor_type_rules = moe_dynamic_tensor_rules(&target);
                }
                let scratch = hf_download_bytes
                    .saturating_add(intermediate_bytes)
                    .saturating_add(out_bytes)
                    .saturating_add(SCRATCH_HEADROOM_BYTES);
                (target, out_bytes, scratch)
            } else {
                let label = out_type.cli_value().to_ascii_uppercase();
                let scratch = hf_download_bytes
                    .saturating_add(intermediate_bytes)
                    .saturating_add(SCRATCH_HEADROOM_BYTES);
                (label, intermediate_bytes, scratch)
            }
        }
        ConversionKind::SafetensorsToMlx => {
            let default_mlx = MlxQuantConfig::default();
            let cfg = mlx.unwrap_or(&default_mlx);
            if let Err(err) = cfg.validate() {
                warnings.push(err);
            }
            // Account for ~0.5 bits/weight overhead from per-group quantization scales and biases.
            let out_bytes = if source_bytes == 0 {
                0
            } else {
                (((source_bytes as f64) * ((f64::from(cfg.bits) + 0.5) / 16.0)).round() as u64)
                    .max(1)
            };
            let scratch = hf_download_bytes
                .saturating_add(out_bytes)
                .saturating_add(SCRATCH_HEADROOM_BYTES);
            (format!("{}-bit", cfg.bits), out_bytes, scratch)
        }
        ConversionKind::QuantizeGguf => {
            let target = resolve_requested_quant(quant, "Q4_K_M", &mut warnings);
            let out_bytes = estimate_quantized_bytes(source_bytes, None, &target, false, recipe);
            let scratch = hf_download_bytes
                .saturating_add(out_bytes)
                .saturating_add(SCRATCH_HEADROOM_BYTES);
            (target, out_bytes, scratch)
        }
    };

    let disk_space_ok =
        available_disk_bytes.is_none_or(|free| free >= estimated_peak_scratch_bytes);
    if let Some(free) = available_disk_bytes
        && !disk_space_ok
    {
        warnings.push(disk_space_warning(free, estimated_peak_scratch_bytes));
    }

    QuantPlanEstimate {
        recommended_quant,
        recipe,
        estimated_output_bytes,
        estimated_peak_scratch_bytes,
        available_disk_bytes,
        disk_space_ok,
        estimated_fit: VramFitLevel::Unknown,
        source_is_lossy: false,
        warnings,
        tensor_type_rules,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelEngine;
    use crate::gguf::{GgufMetadata, LayerBytes, TensorSummary};

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    fn dense_metadata() -> GgufMetadata {
        GgufMetadata {
            version: 3,
            tensor_count: 291,
            kv_count: 20,
            architecture: Some("llama".into()),
            name: Some("Test-8B".into()),
            author: None,
            file_type: Some(32),
            quant_label: Some("BF16".into()),
            block_count: Some(32),
            context_length: Some(131_072),
            embedding_length: Some(4096),
            attention_head_count: Some(32),
            attention_head_count_kv: Some(8),
            feed_forward_length: Some(14_336),
            attention_key_length: Some(128),
            attention_value_length: Some(128),
            expert_count: None,
            expert_used_count: None,
            expert_feed_forward_length: None,
            expert_shared_feed_forward_length: None,
            leading_dense_block_count: None,
            vocab_size: Some(128_256),
            parameter_count: Some(8_000_000_000),
            is_embedding_model: false,
            is_rerank_model: false,
            supports_vision: false,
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
        }
    }

    fn moe_metadata() -> GgufMetadata {
        let mut meta = dense_metadata();
        meta.architecture = Some("qwen3moe".into());
        meta.name = Some("Test-30B-A3B".into());
        meta.block_count = Some(48);
        meta.embedding_length = Some(2048);
        meta.attention_head_count = Some(16);
        meta.attention_head_count_kv = Some(2);
        meta.expert_count = Some(128);
        meta.expert_used_count = Some(8);
        meta.expert_feed_forward_length = Some(768);
        meta.expert_shared_feed_forward_length = Some(768);
        meta
    }

    fn test_model(
        total_bytes: u64,
        quant: Option<&str>,
        metadata: Option<GgufMetadata>,
    ) -> LocalModel {
        LocalModel {
            id: "org/test-model".into(),
            display_name: "Test Model".into(),
            path: PathBuf::from("test.gguf"),
            shard_paths: vec![PathBuf::from("test.gguf")],
            total_bytes,
            modified_at: None,
            quant: quant.map(str::to_string),
            metadata,
            mmproj_path: None,
            source_repo: Some("org/test-model".into()),
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            engine: ModelEngine::LlamaCpp,
            sd_components: None,
            onnx: None,
        }
    }

    #[test]
    fn safetensors_out_type_cli_and_bpw() {
        assert_eq!(SafetensorsOutType::Q8_0.cli_value(), "q8_0");
        assert_eq!(SafetensorsOutType::Q8_0.bits_per_weight(), 8.5);
        assert_eq!(SafetensorsOutType::Bf16.cli_value(), "bf16");
        assert_eq!(SafetensorsOutType::Bf16.bits_per_weight(), 16.0);
        assert_eq!(SafetensorsOutType::F16.cli_value(), "f16");
        assert_eq!(SafetensorsOutType::F16.bits_per_weight(), 16.0);
        assert_eq!(SafetensorsOutType::F32.cli_value(), "f32");
        assert_eq!(SafetensorsOutType::F32.bits_per_weight(), 32.0);
        assert_eq!(SafetensorsOutType::default(), SafetensorsOutType::Q8_0);
    }

    #[test]
    fn serde_round_trip_core_types() {
        let source = SafetensorsSource::HuggingFace {
            repo_id: "org/model".into(),
            revision: Some("main".into()),
        };
        let json = serde_json::to_string(&source).unwrap();
        assert!(json.contains("\"type\":\"hugging_face\""));
        let parsed: SafetensorsSource = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, source);

        let local = SafetensorsSource::LocalDir {
            path: PathBuf::from("models/raw"),
        };
        let json = serde_json::to_string(&local).unwrap();
        assert!(json.contains("\"type\":\"local_dir\""));
        let parsed: SafetensorsSource = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, local);

        let cfg: MlxQuantConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(cfg, MlxQuantConfig::default());
        assert_eq!(cfg.bits, 4);
        assert_eq!(cfg.group_size, 64);
        assert_eq!(cfg.dtype, None);

        assert_eq!(QuantRecipe::default(), QuantRecipe::FitServer);
        assert_eq!(
            serde_json::to_string(&ConversionKind::SafetensorsToMlx).unwrap(),
            "\"safetensors_to_mlx\""
        );
    }

    #[test]
    fn valid_gguf_quant_rejects_injection_and_unknowns() {
        assert!(is_valid_gguf_quant("Q4_K_M"));
        assert!(is_valid_gguf_quant("q6_k"));
        assert!(is_valid_gguf_quant("IQ4_XS"));
        assert!(is_valid_gguf_quant("bf16"));
        assert!(is_valid_gguf_quant("TQ2_0"));
        assert!(is_valid_gguf_quant("Q2_K_S"));

        assert!(!is_valid_gguf_quant(""));
        assert!(!is_valid_gguf_quant("-Q4_K_M"));
        assert!(!is_valid_gguf_quant("--help"));
        assert!(!is_valid_gguf_quant("Q4_K_M --evil"));
        assert!(!is_valid_gguf_quant("Q4_K_M\n"));
        assert!(!is_valid_gguf_quant("NOT_A_QUANT"));
        assert!(!is_valid_gguf_quant("Q4_K_M=foo"));
    }

    #[test]
    fn valid_tensor_pattern_rejects_unsafe_inputs() {
        assert!(is_valid_tensor_pattern(r"token_embd\.weight"));
        assert!(is_valid_tensor_pattern(r"attn_.*"));
        assert!(is_valid_tensor_pattern(
            r"^blk\.[0-9]+\.ffn_.*_exps\.weight$"
        ));
        assert!(is_valid_tensor_pattern(r"blk\.(0|1|2)\.norm"));

        assert!(!is_valid_tensor_pattern(""));
        assert!(!is_valid_tensor_pattern("-attn"));
        assert!(!is_valid_tensor_pattern("--output"));
        assert!(!is_valid_tensor_pattern("attn_.*=q6_k"));
        assert!(!is_valid_tensor_pattern("attn_.*,output"));
        assert!(!is_valid_tensor_pattern("attn .*"));
        assert!(!is_valid_tensor_pattern("attn\nweight"));
        assert!(!is_valid_tensor_pattern("attn\0weight"));
        assert!(!is_valid_tensor_pattern("attn;rm"));
        assert!(!is_valid_tensor_pattern(&"a".repeat(129)));
    }

    #[test]
    fn lossy_quant_classification() {
        assert!(!is_lossy_quant(None));
        assert!(!is_lossy_quant(Some("")));
        assert!(!is_lossy_quant(Some("F32")));
        assert!(!is_lossy_quant(Some("f16")));
        assert!(!is_lossy_quant(Some("BF16")));
        assert!(!is_lossy_quant(Some("Q8_0")));
        assert!(!is_lossy_quant(Some("q8_0_l")));

        assert!(is_lossy_quant(Some("Q6_K")));
        assert!(is_lossy_quant(Some("Q5_K_M")));
        assert!(is_lossy_quant(Some("Q4_K_M")));
        assert!(is_lossy_quant(Some("iq4_xs")));
        assert!(is_lossy_quant(Some("Q3_K_M")));
        assert!(is_lossy_quant(Some("Q2_K")));
        assert!(is_lossy_quant(Some("IQ1_S")));
    }

    #[test]
    fn mlx_config_validation() {
        assert!(MlxQuantConfig::default().validate().is_ok());
        for bits in [2, 3, 4, 6, 8] {
            for group_size in [32, 64, 128] {
                let cfg = MlxQuantConfig {
                    bits,
                    group_size,
                    dtype: Some("bfloat16".into()),
                    ..Default::default()
                };
                assert!(cfg.validate().is_ok());
            }
        }
        assert!(
            MlxQuantConfig {
                bits: 5,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            MlxQuantConfig {
                group_size: 16,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            MlxQuantConfig {
                dtype: Some("float16 --bad".into()),
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            MlxQuantConfig {
                dtype: Some("int8".into()),
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn moe_dynamic_rules_and_estimate_bump() {
        let rules = moe_dynamic_tensor_rules("IQ4_XS");
        assert_eq!(rules.len(), 5);
        assert_eq!(rules[0].pattern, r"token_embd\.weight");
        assert_eq!(rules[0].quant_type, "q6_k");
        assert_eq!(rules[1].pattern, r"output\.weight");
        assert_eq!(rules[1].quant_type, "q6_k");
        assert_eq!(rules[2].pattern, r"attn_.*");
        assert_eq!(rules[2].quant_type, "q6_k");
        assert_eq!(rules[3].pattern, r"ffn_.*_shexp\.weight");
        assert_eq!(rules[3].quant_type, "q6_k");
        assert_eq!(rules[4].pattern, r"ffn_.*_exps\.weight");
        assert_eq!(rules[4].quant_type, "iq4_xs");

        assert!(moe_dynamic_tensor_rules("Q6_K").is_empty());
        assert!(moe_dynamic_tensor_rules("Q8_0").is_empty());
        assert!(moe_dynamic_tensor_rules("BF16").is_empty());

        let dense_est = estimate_quantized_bytes(
            16 * GIB,
            Some("BF16"),
            "IQ4_XS",
            false,
            QuantRecipe::Standard,
        );
        let moe_std_est = estimate_quantized_bytes(
            16 * GIB,
            Some("BF16"),
            "IQ4_XS",
            true,
            QuantRecipe::Standard,
        );
        let moe_dyn_est = estimate_quantized_bytes(
            16 * GIB,
            Some("BF16"),
            "IQ4_XS",
            true,
            QuantRecipe::SmartMoeDynamic,
        );
        let moe_fit_est = estimate_quantized_bytes(
            16 * GIB,
            Some("BF16"),
            "IQ4_XS",
            true,
            QuantRecipe::FitServer,
        );

        assert_eq!(dense_est, moe_std_est);
        assert_eq!(moe_dyn_est, moe_fit_est);
        let ratio = moe_dyn_est as f64 / dense_est as f64;
        assert!(
            (ratio - 1.08).abs() < 0.01,
            "expected ~1.08 bump, got {ratio}"
        );

        // Unknown source quant defaults to 16.0 bpw.
        let unknown_src = estimate_quantized_bytes(
            16 * GIB,
            Some("MYSTERY"),
            "Q8_0",
            false,
            QuantRecipe::Standard,
        );
        let bf16_src =
            estimate_quantized_bytes(16 * GIB, Some("BF16"), "Q8_0", false, QuantRecipe::Standard);
        assert_eq!(unknown_src, bf16_src);
        assert_eq!(
            estimate_quantized_bytes(0, Some("BF16"), "Q4_K_M", false, QuantRecipe::Standard),
            0
        );
    }

    #[test]
    fn fit_server_dense_picks_highest_full_gpu_and_fallbacks() {
        let model = test_model(16 * GIB, Some("BF16"), Some(dense_metadata()));
        let preset = LoadPreset {
            context_length: 4096,
            ..LoadPreset::default()
        };

        // Generous VRAM fits Q8_0 completely on GPU.
        let big = plan_gguf_quant(
            &model,
            &preset,
            QuantRecipe::FitServer,
            None,
            &[],
            24 * GIB,
            32 * GIB,
            Some(64 * GIB),
        );
        assert_eq!(big.recommended_quant, "Q8_0");
        assert_eq!(big.estimated_fit, VramFitLevel::FullGpu);
        assert!(big.tensor_type_rules.is_empty());
        assert!(big.disk_space_ok);
        assert!(!big.source_is_lossy);
        assert!(big.warnings.is_empty());

        // Tight 6.5 GiB VRAM forces a smaller quant (around Q4_K_M / IQ4_XS).
        let tight = plan_gguf_quant(
            &model,
            &preset,
            QuantRecipe::FitServer,
            None,
            &[],
            7 * GIB,
            16 * GIB,
            Some(64 * GIB),
        );
        assert_eq!(tight.estimated_fit, VramFitLevel::FullGpu);
        assert!(matches!(
            tight.recommended_quant.as_str(),
            "Q4_K_M" | "IQ4_XS" | "Q3_K_M" | "Q5_K_M"
        ));

        // 1 GiB VRAM + huge RAM falls back to highest-quality PartialOffload (Q8_0).
        let partial = plan_gguf_quant(
            &model,
            &preset,
            QuantRecipe::FitServer,
            None,
            &[],
            GIB,
            32 * GIB,
            None,
        );
        assert_eq!(partial.recommended_quant, "Q8_0");
        assert_eq!(partial.estimated_fit, VramFitLevel::PartialOffload);
        assert!(partial.disk_space_ok);

        // Zero VRAM + zero RAM yields Unknown fit and falls back to IQ4_XS.
        let fallback = plan_gguf_quant(
            &model,
            &preset,
            QuantRecipe::FitServer,
            None,
            &[],
            0,
            0,
            None,
        );
        assert_eq!(fallback.recommended_quant, "IQ4_XS");
        assert_eq!(fallback.estimated_fit, VramFitLevel::Unknown);
    }

    #[test]
    fn fit_server_moe_applies_dynamic_rules_and_handles_tensor_summary() {
        let mut meta = moe_metadata();
        meta.tensor_summary = Some(TensorSummary {
            complete: true,
            total_bytes: 60 * GIB,
            elements: 30_000_000_000,
            token_embd_bytes: 512 * MIB,
            layers: vec![LayerBytes {
                dense: 100 * MIB,
                experts: 1100 * MIB,
            }],
        });
        let model = test_model(60 * GIB, Some("BF16"), Some(meta));
        let preset = LoadPreset {
            context_length: 4096,
            ..LoadPreset::default()
        };

        let plan = plan_gguf_quant(
            &model,
            &preset,
            QuantRecipe::FitServer,
            None,
            &[],
            24 * GIB,
            32 * GIB,
            Some(64 * GIB),
        );
        assert_eq!(plan.estimated_fit, VramFitLevel::FullGpu);
        assert!(is_below_q6_k(&plan.recommended_quant));
        assert_eq!(plan.tensor_type_rules.len(), 5);
        assert_eq!(
            plan.tensor_type_rules[4].quant_type,
            plan.recommended_quant.to_ascii_lowercase()
        );
    }

    #[test]
    fn plan_gguf_quant_recipes_warnings_and_disk_check() {
        let dense = test_model(5 * GIB, Some("Q4_K_M"), Some(dense_metadata()));
        let preset = LoadPreset::default();

        let moe_on_dense = plan_gguf_quant(
            &dense,
            &preset,
            QuantRecipe::SmartMoeDynamic,
            None,
            &[],
            16 * GIB,
            32 * GIB,
            Some(GIB),
        );
        assert_eq!(moe_on_dense.recommended_quant, "IQ4_XS");
        assert!(moe_on_dense.tensor_type_rules.is_empty());
        assert!(moe_on_dense.source_is_lossy);
        assert!(!moe_on_dense.disk_space_ok);
        assert!(
            moe_on_dense
                .warnings
                .iter()
                .any(|w| w.contains("dense (not MoE)"))
        );
        assert!(
            moe_on_dense
                .warnings
                .iter()
                .any(|w| w.contains("lossy-quantized"))
        );
        assert!(
            moe_on_dense
                .warnings
                .iter()
                .any(|w| w.contains("Insufficient free disk space"))
        );

        let custom_rules = vec![TensorTypeOverride {
            pattern: r"output\.weight".into(),
            quant_type: "q8_0".into(),
        }];
        let custom = plan_gguf_quant(
            &dense,
            &preset,
            QuantRecipe::Custom,
            Some("Q5_K_M"),
            &custom_rules,
            16 * GIB,
            32 * GIB,
            Some(20 * GIB),
        );
        assert_eq!(custom.recommended_quant, "Q5_K_M");
        assert_eq!(custom.tensor_type_rules, custom_rules);
        assert!(custom.disk_space_ok);

        let invalid = plan_gguf_quant(
            &dense,
            &preset,
            QuantRecipe::Standard,
            Some("--bad-flag"),
            &[],
            16 * GIB,
            32 * GIB,
            Some(20 * GIB),
        );
        assert_eq!(invalid.recommended_quant, "Q4_K_M");
        assert!(
            invalid
                .warnings
                .iter()
                .any(|w| w.contains("Invalid quantization target"))
        );
    }

    #[test]
    fn estimate_safetensors_plan_gguf_chained_and_mlx_and_disk() {
        // Local safetensors -> BF16 GGUF only.
        let unchained = estimate_safetensors_plan(
            16 * GIB,
            ConversionKind::SafetensorsToGguf,
            SafetensorsOutType::Bf16,
            None,
            QuantRecipe::Standard,
            None,
            false,
            Some(32 * GIB),
        );
        assert_eq!(unchained.recommended_quant, "BF16");
        assert_eq!(unchained.estimated_output_bytes, 16 * GIB);
        assert_eq!(unchained.estimated_peak_scratch_bytes, 16 * GIB + 512 * MIB);
        assert_eq!(unchained.estimated_fit, VramFitLevel::Unknown);
        assert!(!unchained.source_is_lossy);
        assert!(unchained.disk_space_ok);

        // Remote HF safetensors -> Q8_0 intermediate -> Q4_K_M final.
        let chained = estimate_safetensors_plan(
            16 * GIB,
            ConversionKind::SafetensorsToGguf,
            SafetensorsOutType::Q8_0,
            Some("Q4_K_M"),
            QuantRecipe::Standard,
            None,
            true,
            Some(10 * GIB),
        );
        assert_eq!(chained.recommended_quant, "Q4_K_M");
        let expected_inter = (16 * GIB) as f64 * (8.5 / 16.0);
        let expected_out = (16 * GIB) as f64 * (4.65 / 16.0);
        let expected_scratch =
            16 * GIB + expected_inter.round() as u64 + expected_out.round() as u64 + 512 * MIB;
        assert_eq!(chained.estimated_output_bytes, expected_out.round() as u64);
        assert_eq!(chained.estimated_peak_scratch_bytes, expected_scratch);
        assert!(!chained.disk_space_ok);
        assert!(
            chained
                .warnings
                .iter()
                .any(|w| w.contains("Insufficient free disk space"))
        );

        // MLX 4-bit remote HF conversion includes +0.5 bpw overhead and download scratch.
        let mlx_cfg = MlxQuantConfig {
            bits: 4,
            group_size: 64,
            dtype: Some("float16".into()),
            ..Default::default()
        };
        let mlx_plan = estimate_safetensors_plan(
            16 * GIB,
            ConversionKind::SafetensorsToMlx,
            SafetensorsOutType::default(),
            None,
            QuantRecipe::Standard,
            Some(&mlx_cfg),
            true,
            Some(32 * GIB),
        );
        assert_eq!(mlx_plan.recommended_quant, "4-bit");
        let expected_mlx = ((16 * GIB) as f64 * (4.5 / 16.0)).round() as u64;
        assert_eq!(mlx_plan.estimated_output_bytes, expected_mlx);
        assert_eq!(
            mlx_plan.estimated_peak_scratch_bytes,
            16 * GIB + expected_mlx + 512 * MIB
        );
        assert!(mlx_plan.disk_space_ok);
        assert!(mlx_plan.warnings.is_empty());

        // Invalid MLX config surfaces validation warning.
        let bad_mlx = MlxQuantConfig {
            bits: 7,
            group_size: 64,
            dtype: None,
            ..Default::default()
        };
        let bad_plan = estimate_safetensors_plan(
            4 * GIB,
            ConversionKind::SafetensorsToMlx,
            SafetensorsOutType::default(),
            None,
            QuantRecipe::Standard,
            Some(&bad_mlx),
            false,
            None,
        );
        assert!(
            bad_plan
                .warnings
                .iter()
                .any(|w| w.contains("Unsupported MLX bits value 7"))
        );
    }

    #[test]
    fn tq2_bpw_and_cpu_override_tensor_clearing() {
        let est = estimate_quantized_bytes(
            16 * GIB,
            Some("TQ2_0"),
            "TQ2_0",
            false,
            QuantRecipe::Standard,
        );
        assert_eq!(est, 16 * GIB);
        let from_bf16 = estimate_quantized_bytes(
            16 * GIB,
            Some("BF16"),
            "TQ2_0",
            false,
            QuantRecipe::Standard,
        );
        let expected = ((16 * GIB) as f64 * (2.06 / 16.0)).round() as u64;
        assert_eq!(from_bf16, expected);

        let mut meta = dense_metadata();
        meta.tensors = vec![crate::gguf::TensorInfo {
            name: "blk.0.ffn_gate.weight".into(),
            bytes: 12 * GIB,
            elements: 1000,
        }];
        let model = test_model(16 * GIB, Some("BF16"), Some(meta));

        let preset_with_cpu_pin = LoadPreset {
            context_length: 4096,
            extra_args: vec!["--override-tensor".into(), "blk\\.0\\..*=CPU".into()],
            ..LoadPreset::default()
        };
        let planned = plan_gguf_quant(
            &model,
            &preset_with_cpu_pin,
            QuantRecipe::FitServer,
            None,
            &[],
            6 * GIB,
            64 * GIB,
            Some(64 * GIB),
        );
        // Without clearing `meta.tensors`, subtracting 12 GiB from a hypothetical Q8_0 (8.5 GiB)
        // would produce 0 weight bytes and falsely pick Q8_0 as FullGpu on a 6 GiB GPU.
        assert_eq!(planned.estimated_fit, VramFitLevel::FullGpu);
        assert_ne!(planned.recommended_quant, "Q8_0");
    }
}
