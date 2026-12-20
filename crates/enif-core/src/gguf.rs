use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_KEEP: usize = 32;
/// Integer arrays up to this length are kept (per-layer values); longer ones (tokenizer data) are skipped.
const MAX_KEPT_INT_ARRAY: u64 = 1_024;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("Not a valid GGUF file (bad magic bytes)")]
    InvalidMagic,
    #[error("Unsupported GGUF version: {0}")]
    UnsupportedVersion(u32),
    #[error("Unknown GGUF metadata value type: {0}")]
    UnknownValueType(u32),
    #[error("Corrupt or oversized string length: {0}")]
    OversizedString(u64),
    #[error("Invalid UTF-8 in GGUF header")]
    InvalidUtf8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GgufMetadata {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub author: Option<String>,
    pub file_type: Option<u32>,
    pub quant_label: Option<String>,
    pub block_count: Option<u32>,
    pub context_length: Option<u32>,
    pub embedding_length: Option<u32>,
    pub attention_head_count: Option<u32>,
    pub attention_head_count_kv: Option<u32>,
    pub feed_forward_length: Option<u32>,
    #[serde(default)]
    pub attention_key_length: Option<u32>,
    #[serde(default)]
    pub attention_value_length: Option<u32>,
    #[serde(default)]
    pub expert_count: Option<u32>,
    #[serde(default)]
    pub expert_used_count: Option<u32>,
    #[serde(default)]
    pub expert_feed_forward_length: Option<u32>,
    #[serde(default)]
    pub expert_shared_feed_forward_length: Option<u32>,
    #[serde(default)]
    pub leading_dense_block_count: Option<u32>,
    pub vocab_size: Option<u32>,
    pub parameter_count: Option<u64>,
    pub is_embedding_model: bool,
    #[serde(default)]
    pub is_rerank_model: bool,
    pub supports_vision: bool,
    pub has_chat_template: bool,
    pub split_count: Option<u32>,
    pub split_index: Option<u32>,
    /// Hybrid attention: every N-th layer is full attention, the rest keep no KV cache.
    #[serde(default)]
    pub full_attention_interval: Option<u32>,
    /// Per-layer KV head counts when the model stores them as an array (0 = no KV cache).
    #[serde(default)]
    pub kv_heads_per_layer: Option<Vec<u32>>,
    /// Sliding-window attention size (tokens) for the layers that use it.
    #[serde(default)]
    pub sliding_window: Option<u32>,
    #[serde(default)]
    pub sliding_window_pattern: Option<SlidingPattern>,
    /// Multi-head latent attention: compressed KV rank (DeepSeek, GLM and similar).
    #[serde(default)]
    pub kv_lora_rank: Option<u32>,
    #[serde(default)]
    pub rope_dimension_count: Option<u32>,
    /// Multi-token-prediction (NextN) layers inside the model file, usable for speculative decoding.
    #[serde(default)]
    pub nextn_predict_layers: Option<u32>,
    /// Generates speech audio: set on a multimodal projector with an audio generation encoder
    /// (`clip.has_gen_audio_encoder`), and copied onto the text model it belongs to.
    #[serde(default)]
    pub generates_audio: bool,
    /// Sizes derived from the tensor table.
    #[serde(default)]
    pub tensor_summary: Option<TensorSummary>,
    /// Every tensor's name and size (not sent to clients; used for `--override-tensor` planning).
    #[serde(skip)]
    pub tensors: Vec<TensorInfo>,
}

/// Which layers use sliding-window attention.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlidingPattern {
    /// Every N-th layer is global; the others use the window.
    Period(u32),
    /// One flag per layer: `true` = sliding window.
    PerLayer(Vec<bool>),
}

/// One tensor of the model file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    pub bytes: u64,
    pub elements: u64,
}

/// Bytes per transformer block, split into routed experts and the rest.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerBytes {
    pub dense: u64,
    pub experts: u64,
}

/// Totals from the tensor table.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSummary {
    /// The table covers the whole model (single-file GGUF); split files list only their part.
    pub complete: bool,
    pub total_bytes: u64,
    pub elements: u64,
    /// Input token embeddings, which llama.cpp keeps in host memory.
    pub token_embd_bytes: u64,
    /// Indexed by block number.
    pub layers: Vec<LayerBytes>,
}

impl TensorSummary {
    fn from_tensors(tensors: &[TensorInfo], split_count: Option<u32>) -> Option<Self> {
        if tensors.is_empty() {
            return None;
        }
        let mut summary = Self {
            complete: split_count.is_none_or(|n| n <= 1),
            ..Self::default()
        };
        for t in tensors {
            summary.total_bytes += t.bytes;
            summary.elements += t.elements;
            if t.name == "token_embd.weight" {
                summary.token_embd_bytes += t.bytes;
            }
            if let Some(layer) = block_index(&t.name) {
                if summary.layers.len() <= layer {
                    summary.layers.resize(layer + 1, LayerBytes::default());
                }
                let entry = &mut summary.layers[layer];
                if t.name.contains("_exps") {
                    entry.experts += t.bytes;
                } else {
                    entry.dense += t.bytes;
                }
            }
        }
        Some(summary)
    }
}

/// `blk.12.ffn_up_exps.weight` → 12.
fn block_index(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// KV cache shape of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvLayer {
    /// KV heads (0 = recurrent or linear-attention layer without a KV cache).
    pub heads: u32,
    /// The layer attends only to the last `sliding_window` tokens.
    pub sliding: bool,
}

impl GgufMetadata {
    /// Per-layer KV cache shape: hybrid models skip their recurrent layers, and sliding-window
    /// layers are marked so their cache can be capped at the window.
    pub fn kv_layers(&self) -> Vec<KvLayer> {
        let layers = self.block_count.unwrap_or(DEFAULT_LAYERS) as usize;
        let heads = self.attention_head_count.unwrap_or(DEFAULT_HEADS).max(1);
        let kv_heads = self.attention_head_count_kv.unwrap_or(heads).max(1);
        let per_layer_heads: Vec<u32> =
            match self.kv_heads_per_layer.as_ref().filter(|v| !v.is_empty()) {
                Some(per_layer) => per_layer.clone(),
                None => (0..layers)
                    .map(|il| match self.full_attention_interval {
                        Some(n) if n > 1 => {
                            if (il + 1) % n as usize == 0 {
                                kv_heads
                            } else {
                                0
                            }
                        }
                        _ => kv_heads,
                    })
                    .collect(),
            };
        let pattern = self
            .sliding_window
            .and(self.sliding_window_pattern.clone().or_else(|| {
                // Architectures whose GGUFs carry the window but not the layer pattern.
                let arch = self
                    .architecture
                    .as_deref()
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                if arch.starts_with("gemma3") || arch.starts_with("gemma4") {
                    Some(SlidingPattern::Period(GEMMA3_GLOBAL_EVERY))
                } else if arch == "gemma2" {
                    Some(SlidingPattern::Period(GEMMA2_GLOBAL_EVERY))
                } else if arch == "cohere2" {
                    Some(SlidingPattern::Period(COHERE2_GLOBAL_EVERY))
                } else {
                    None
                }
            }));
        per_layer_heads
            .iter()
            .enumerate()
            .map(|(il, &heads)| KvLayer {
                heads,
                sliding: match &pattern {
                    Some(SlidingPattern::PerLayer(flags)) => {
                        flags.get(il).copied().unwrap_or(false)
                    }
                    Some(SlidingPattern::Period(n)) if *n > 1 => (il + 1) % *n as usize != 0,
                    _ => false,
                },
            })
            .collect()
    }

    /// Sum of KV heads over all layers that keep a KV cache.
    pub fn kv_head_layers(&self) -> u64 {
        self.kv_layers().iter().map(|l| u64::from(l.heads)).sum()
    }
}

/// Fallbacks when a GGUF header lacks layer or head counts.
const DEFAULT_LAYERS: u32 = 32;
const DEFAULT_HEADS: u32 = 32;
/// Sliding-window layouts (one global layer every N) of architectures that do not store them.
const GEMMA3_GLOBAL_EVERY: u32 = 6;
const GEMMA2_GLOBAL_EVERY: u32 = 2;
const COHERE2_GLOBAL_EVERY: u32 = 4;

impl GgufMetadata {
    /// Returns true when the GGUF header advertises a Mixture-of-Experts architecture (`expert_count > 1`).
    pub fn is_moe(&self) -> bool {
        self.expert_count.is_some_and(|n| n > 1)
    }

    /// Number of transformer layers containing routed MoE experts.
    pub fn moe_layer_count(&self) -> u32 {
        if !self.is_moe() {
            return 0;
        }
        let blocks = self.block_count.unwrap_or(0);
        let leading_dense = self.leading_dense_block_count.unwrap_or(0).min(blocks);
        blocks.saturating_sub(leading_dense)
    }

    /// Estimates the share (`0.0..=0.96`) of total model weight bytes stored in routed MoE expert tensors.
    pub fn estimated_moe_weight_fraction(&self) -> f64 {
        if !self.is_moe() {
            return 0.0;
        }
        let Some(blocks) = self.block_count.filter(|&b| b > 0) else {
            return 0.85;
        };
        let Some(embed) = self.embedding_length.filter(|&d| d > 0) else {
            return 0.85;
        };
        let n_experts = f64::from(self.expert_count.unwrap_or(0));
        let l = f64::from(blocks);
        let l_dense = f64::from(self.leading_dense_block_count.unwrap_or(0).min(blocks));
        let l_moe = (l - l_dense).max(1.0);
        let d = f64::from(embed);
        let f_exp = f64::from(
            self.expert_feed_forward_length
                .or(self.feed_forward_length)
                .unwrap_or(embed),
        );
        let f_dense = f64::from(self.feed_forward_length.unwrap_or((embed * 8) / 3));
        let f_shared = f64::from(self.expert_shared_feed_forward_length.unwrap_or(0));
        let v = f64::from(self.vocab_size.unwrap_or(128_000));

        let moe_params = l_moe * n_experts * 3.0 * d * f_exp;
        let dense_params = l * (4.0 * d * d)
            + l_dense * (3.0 * d * f_dense)
            + l_moe * (3.0 * d * f_shared)
            + 2.0 * v * d;
        let total = moe_params + dense_params;
        if total <= 0.0 {
            return 0.85;
        }
        (moe_params / total).clamp(0.50, 0.96)
    }
}

#[derive(Debug, Clone)]
enum ScalarValue {
    UInt(u64),
    Int(i64),
    Float(#[allow(dead_code)] f64),
    Bool(#[allow(dead_code)] bool),
    String(String),
    ArrayLen(u64),
    /// Small integer arrays (per-layer values such as `attention.head_count_kv` on hybrid models).
    UIntArray(Vec<u64>),
}

impl ScalarValue {
    fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::UInt(v) => Some(v),
            Self::Int(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

pub fn parse_gguf_file(path: &Path) -> Result<GgufMetadata, GgufError> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut meta = parse_gguf_reader(&mut reader)?;
    if meta.quant_label.is_none()
        && let Some(file_name) = path.file_name().and_then(|s| s.to_str())
    {
        meta.quant_label = infer_quant_from_filename(file_name);
    }
    Ok(meta)
}

pub fn parse_gguf_reader<R: Read>(reader: &mut R) -> Result<GgufMetadata, GgufError> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic);
    }

    let version = read_u32(reader)?;
    if version != 2 && version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }

    let tensor_count = read_u64(reader)?;
    let kv_count = read_u64(reader)?;

    let mut kv = BTreeMap::<String, ScalarValue>::new();
    let mut has_vision_key = false;

    // Guard against absurd headers on corrupt files.
    let capped_kv = kv_count.min(65_536);
    for _ in 0..capped_kv {
        let key = read_gguf_string(reader)?;
        let value_type = read_u32(reader)?;
        let val = read_gguf_value(reader, value_type)?;

        if key.starts_with("clip.") || key.contains(".vision.") || key == "mmproj" {
            has_vision_key = true;
        }

        // Only retain useful summary metadata keys so huge tokenizers don't bloat memory.
        if is_interesting_key(&key) {
            kv.insert(key, val);
        }
    }

    // The tensor table follows the key/value section; a damaged table only loses the sizes.
    let tensors = read_tensor_infos(reader, tensor_count).unwrap_or_default();

    let architecture = kv
        .get("general.architecture")
        .and_then(ScalarValue::as_str)
        .map(ToOwned::to_owned);
    let name = kv
        .get("general.name")
        .and_then(ScalarValue::as_str)
        .map(ToOwned::to_owned);
    let author = kv
        .get("general.author")
        .and_then(ScalarValue::as_str)
        .map(ToOwned::to_owned);
    let file_type = kv.get("general.file_type").and_then(ScalarValue::as_u32);
    let quant_label = file_type
        .and_then(file_type_to_label)
        .map(ToOwned::to_owned);

    let arch_get = |suffix: &str| -> Option<&ScalarValue> {
        let arch = architecture.as_deref()?;
        kv.get(&format!("{arch}.{suffix}"))
    };

    let block_count = arch_get("block_count").and_then(ScalarValue::as_u32);
    let context_length = arch_get("context_length").and_then(ScalarValue::as_u32);
    let embedding_length = arch_get("embedding_length").and_then(ScalarValue::as_u32);
    let attention_head_count = arch_get("attention.head_count").and_then(ScalarValue::as_u32);
    // Hybrid models list KV heads per layer; 0 marks a recurrent/linear-attention layer.
    let kv_heads_per_layer: Option<Vec<u32>> = match arch_get("attention.head_count_kv") {
        Some(ScalarValue::UIntArray(values)) => Some(
            values
                .iter()
                .map(|v| u32::try_from(*v).unwrap_or(u32::MAX))
                .collect(),
        ),
        _ => None,
    };
    let attention_head_count_kv = arch_get("attention.head_count_kv")
        .and_then(ScalarValue::as_u32)
        .or_else(|| {
            kv_heads_per_layer
                .as_ref()
                .and_then(|v| v.iter().copied().max())
        })
        .or(attention_head_count);
    let full_attention_interval = arch_get("full_attention_interval").and_then(ScalarValue::as_u32);
    let sliding_window = arch_get("attention.sliding_window").and_then(ScalarValue::as_u32);
    // Either a period (every N-th layer is global) or one flag per layer (1 = sliding window).
    let sliding_window_pattern = match arch_get("attention.sliding_window_pattern") {
        Some(ScalarValue::UIntArray(flags)) => Some(SlidingPattern::PerLayer(
            flags.iter().map(|f| *f != 0).collect(),
        )),
        Some(v) => v.as_u32().map(SlidingPattern::Period),
        None => None,
    };
    let kv_lora_rank = arch_get("attention.kv_lora_rank").and_then(ScalarValue::as_u32);
    let nextn_predict_layers = arch_get("nextn_predict_layers").and_then(ScalarValue::as_u32);
    let rope_dimension_count = arch_get("rope.dimension_count").and_then(ScalarValue::as_u32);
    let feed_forward_length = arch_get("feed_forward_length").and_then(ScalarValue::as_u32);
    let attention_key_length = arch_get("attention.key_length").and_then(ScalarValue::as_u32);
    let attention_value_length = arch_get("attention.value_length").and_then(ScalarValue::as_u32);
    let expert_count = arch_get("expert_count").and_then(ScalarValue::as_u32);
    let expert_used_count = arch_get("expert_used_count").and_then(ScalarValue::as_u32);
    let expert_feed_forward_length =
        arch_get("expert_feed_forward_length").and_then(ScalarValue::as_u32);
    let expert_shared_feed_forward_length =
        arch_get("expert_shared_feed_forward_length").and_then(ScalarValue::as_u32);
    let leading_dense_block_count =
        arch_get("leading_dense_block_count").and_then(ScalarValue::as_u32);

    let vocab_size = arch_get("vocab_size")
        .and_then(ScalarValue::as_u32)
        .or_else(|| {
            kv.get("tokenizer.ggml.tokens").and_then(|v| match *v {
                ScalarValue::ArrayLen(n) => u32::try_from(n).ok(),
                _ => None,
            })
        });

    let tensor_summary = TensorSummary::from_tensors(
        &tensors,
        kv.get("split.count").and_then(ScalarValue::as_u32),
    );
    let parameter_count = kv
        .get("general.parameter_count")
        .and_then(ScalarValue::as_u64)
        .or_else(|| {
            tensor_summary
                .as_ref()
                .filter(|t| t.complete)
                .map(|t| t.elements)
        })
        .or_else(|| {
            estimate_parameter_count(
                block_count,
                embedding_length,
                feed_forward_length,
                vocab_size,
                expert_count,
                expert_feed_forward_length,
                expert_shared_feed_forward_length,
                leading_dense_block_count,
            )
        });

    let arch_lower = architecture
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let name_lower = name.as_deref().unwrap_or_default().to_ascii_lowercase();
    let pooling_type = arch_get("pooling_type").and_then(ScalarValue::as_u32);
    // LLAMA_POOLING_TYPE_RANK == 4 in llama.h.
    let is_rerank_model = pooling_type == Some(4) || name_lower.contains("rerank");
    let is_embedding_model = !is_rerank_model
        && (matches!(
            arch_lower.as_str(),
            "bert"
                | "nomic-bert"
                | "nomic-bert-moe"
                | "jina-bert-v2"
                | "jina-bert-v3"
                | "bge"
                | "roberta"
                | "xlm-roberta"
                | "modern-bert"
                | "neo-bert"
        ) || pooling_type.is_some());

    let supports_vision = has_vision_key
        || arch_lower.contains("vl")
        || arch_lower.contains("clip")
        || arch_lower.contains("llava")
        || arch_lower.contains("mllama");

    let generates_audio = matches!(kv.get(GEN_AUDIO_ENCODER_KEY), Some(ScalarValue::Bool(true)));
    let has_chat_template = kv.contains_key("tokenizer.chat_template");
    let split_count = kv.get("split.count").and_then(ScalarValue::as_u32);
    let split_index = kv.get("split.no").and_then(ScalarValue::as_u32);

    Ok(GgufMetadata {
        version,
        tensor_count,
        kv_count,
        architecture,
        name,
        author,
        file_type,
        quant_label,
        block_count,
        context_length,
        embedding_length,
        attention_head_count,
        attention_head_count_kv,
        feed_forward_length,
        attention_key_length,
        attention_value_length,
        expert_count,
        expert_used_count,
        expert_feed_forward_length,
        expert_shared_feed_forward_length,
        leading_dense_block_count,
        vocab_size,
        parameter_count,
        is_embedding_model,
        is_rerank_model,
        supports_vision,
        has_chat_template,
        split_count,
        split_index,
        full_attention_interval,
        kv_heads_per_layer,
        sliding_window,
        sliding_window_pattern,
        kv_lora_rank,
        rope_dimension_count,
        nextn_predict_layers,
        generates_audio,
        tensor_summary,
        tensors,
    })
}

/// Projector key of llama.cpp's multimodal library for models that generate audio (TTS).
const GEN_AUDIO_ENCODER_KEY: &str = "clip.has_gen_audio_encoder";

fn is_interesting_key(key: &str) -> bool {
    key == GEN_AUDIO_ENCODER_KEY
        || key.starts_with("general.")
        || key.starts_with("split.")
        || key == "tokenizer.chat_template"
        || key == "tokenizer.ggml.tokens"
        || key.ends_with(".block_count")
        || key.ends_with(".context_length")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.value_length")
        || key.ends_with(".feed_forward_length")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_used_count")
        || key.ends_with(".expert_feed_forward_length")
        || key.ends_with(".expert_shared_feed_forward_length")
        || key.ends_with(".leading_dense_block_count")
        || key.ends_with(".vocab_size")
        || key.ends_with(".pooling_type")
        || key.ends_with(".full_attention_interval")
        || key.ends_with(".attention.sliding_window")
        || key.ends_with(".attention.sliding_window_pattern")
        || key.ends_with(".attention.kv_lora_rank")
        || key.ends_with(".rope.dimension_count")
        || key.ends_with(".nextn_predict_layers")
}

#[allow(clippy::too_many_arguments)]
fn estimate_parameter_count(
    blocks: Option<u32>,
    embed: Option<u32>,
    ffn: Option<u32>,
    vocab: Option<u32>,
    expert_count: Option<u32>,
    expert_ffn: Option<u32>,
    expert_shared_ffn: Option<u32>,
    leading_dense_blocks: Option<u32>,
) -> Option<u64> {
    let l = u64::from(blocks?);
    let d = u64::from(embed?);
    let f = u64::from(ffn.unwrap_or((embed? * 8) / 3));
    let v = u64::from(vocab.unwrap_or(32_000));
    let embeddings = 2 * v * d;

    if let Some(n_exp) = expert_count.filter(|&n| n > 1) {
        let l_dense = u64::from(leading_dense_blocks.unwrap_or(0)).min(l);
        let l_moe = l.saturating_sub(l_dense);
        let f_exp = u64::from(expert_ffn.or(ffn).unwrap_or(embed?));
        let f_shared = u64::from(expert_shared_ffn.unwrap_or(0));
        let attn = l * 4 * d * d;
        let dense_ffn = l_dense * 3 * d * f;
        let routed_ffn = l_moe * u64::from(n_exp) * 3 * d * f_exp;
        let shared_ffn = l_moe * 3 * d * f_shared;
        Some(attn + dense_ffn + routed_ffn + shared_ffn + embeddings)
    } else {
        // Standard transformer approximation: attention (~4*d^2) + SwiGLU FFN (~3*d*f) per layer + embeddings.
        let per_layer = 4 * d * d + 3 * d * f;
        Some(l * per_layer + embeddings)
    }
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, GgufError> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16, GgufError> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, GgufError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, GgufError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn skip_exact<R: Read>(r: &mut R, mut n: u64) -> Result<(), GgufError> {
    let mut buf = [0u8; 4096];
    while n > 0 {
        let chunk = (n as usize).min(buf.len());
        r.read_exact(&mut buf[..chunk])?;
        n -= chunk as u64;
    }
    Ok(())
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String, GgufError> {
    let len = read_u64(r)?;
    if len > MAX_STRING_LEN {
        return Err(GgufError::OversizedString(len));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8)
}

fn skip_gguf_string<R: Read>(r: &mut R) -> Result<(), GgufError> {
    let len = read_u64(r)?;
    if len > MAX_STRING_LEN {
        return Err(GgufError::OversizedString(len));
    }
    skip_exact(r, len)
}

/// Integer element types (u8–i32, u64, i64).
fn is_integer_type(value_type: u32) -> bool {
    matches!(value_type, 0..=5 | 7 | 10 | 11)
}

fn fixed_type_width(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1), // u8, i8, bool
        2 | 3 => Some(2),     // u16, i16
        4..=6 => Some(4),     // u32, i32, f32
        10..=12 => Some(8),   // u64, i64, f64
        _ => None,
    }
}

/// Largest tensor table read (guards against corrupt headers).
const MAX_TENSORS: u64 = 200_000;
const MAX_TENSOR_DIMS: u32 = 8;

/// `(bytes per block, elements per block)` of ggml tensor types.
fn ggml_type_size(ty: u32) -> Option<(u64, u64)> {
    Some(match ty {
        0 => (4, 1),      // F32
        1 => (2, 1),      // F16
        2 => (18, 32),    // Q4_0
        3 => (20, 32),    // Q4_1
        6 => (22, 32),    // Q5_0
        7 => (24, 32),    // Q5_1
        8 => (34, 32),    // Q8_0
        9 => (36, 32),    // Q8_1
        10 => (84, 256),  // Q2_K
        11 => (110, 256), // Q3_K
        12 => (144, 256), // Q4_K
        13 => (176, 256), // Q5_K
        14 => (210, 256), // Q6_K
        15 => (292, 256), // Q8_K
        16 => (66, 256),  // IQ2_XXS
        17 => (74, 256),  // IQ2_XS
        18 => (98, 256),  // IQ3_XXS
        19 => (50, 256),  // IQ1_S
        20 => (18, 32),   // IQ4_NL
        21 => (110, 256), // IQ3_S
        22 => (82, 256),  // IQ2_S
        23 => (136, 256), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (2, 1),     // I16
        26 => (4, 1),     // I32
        27 => (8, 1),     // I64
        28 => (8, 1),     // F64
        29 => (56, 256),  // IQ1_M
        30 => (2, 1),     // BF16
        34 => (54, 256),  // TQ1_0
        35 => (66, 256),  // TQ2_0
        39 => (17, 32),   // MXFP4
        _ => return None,
    })
}

fn read_tensor_infos<R: Read>(r: &mut R, count: u64) -> Result<Vec<TensorInfo>, GgufError> {
    let count = count.min(MAX_TENSORS);
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let name = read_gguf_string(r)?;
        let n_dims = read_u32(r)?;
        if n_dims > MAX_TENSOR_DIMS {
            return Err(GgufError::UnknownValueType(n_dims));
        }
        let mut elements: u64 = 1;
        for _ in 0..n_dims {
            elements = elements.saturating_mul(read_u64(r)?);
        }
        let ty = read_u32(r)?;
        let _offset = read_u64(r)?;
        // Unknown (newer) types still count their elements; their size stays unknown (0).
        let bytes = ggml_type_size(ty).map_or(0, |(block_bytes, block_elems)| {
            elements.div_ceil(block_elems).saturating_mul(block_bytes)
        });
        out.push(TensorInfo {
            name,
            bytes,
            elements,
        });
    }
    Ok(out)
}

fn read_gguf_value<R: Read>(r: &mut R, value_type: u32) -> Result<ScalarValue, GgufError> {
    match value_type {
        0 => Ok(ScalarValue::UInt(u64::from(read_u8(r)?))),
        1 => Ok(ScalarValue::Int(i64::from(read_u8(r)? as i8))),
        2 => Ok(ScalarValue::UInt(u64::from(read_u16(r)?))),
        3 => Ok(ScalarValue::Int(i64::from(read_u16(r)? as i16))),
        4 => Ok(ScalarValue::UInt(u64::from(read_u32(r)?))),
        5 => Ok(ScalarValue::Int(i64::from(read_u32(r)? as i32))),
        6 => Ok(ScalarValue::Float(f64::from(f32::from_bits(read_u32(r)?)))),
        7 => Ok(ScalarValue::Bool(read_u8(r)? != 0)),
        8 => Ok(ScalarValue::String(read_gguf_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if is_integer_type(elem_type) && count <= MAX_KEPT_INT_ARRAY {
                let mut values = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    match read_gguf_value(r, elem_type)? {
                        ScalarValue::UInt(v) => values.push(v),
                        ScalarValue::Int(v) => values.push(u64::try_from(v).unwrap_or(0)),
                        ScalarValue::Bool(b) => values.push(u64::from(b)),
                        _ => values.push(0),
                    }
                }
                return Ok(ScalarValue::UIntArray(values));
            }
            if let Some(width) = fixed_type_width(elem_type) {
                skip_exact(r, count.saturating_mul(width))?;
            } else if elem_type == 8 {
                for _ in 0..count {
                    skip_gguf_string(r)?;
                }
            } else if elem_type == 9 {
                // Rare nested arrays: skip recursively.
                for _ in 0..count.min(MAX_ARRAY_KEEP as u64) {
                    let _ = read_gguf_value(r, 9)?;
                }
            } else {
                return Err(GgufError::UnknownValueType(elem_type));
            }
            Ok(ScalarValue::ArrayLen(count))
        }
        10 => Ok(ScalarValue::UInt(read_u64(r)?)),
        11 => Ok(ScalarValue::Int(read_u64(r)? as i64)),
        12 => Ok(ScalarValue::Float(f64::from_bits(read_u64(r)?))),
        other => Err(GgufError::UnknownValueType(other)),
    }
}

/// Maps `general.file_type` enum values from `llama.cpp` to readable quantization labels.
pub fn file_type_to_label(file_type: u32) -> Option<&'static str> {
    Some(match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        _ => return None,
    })
}

/// Extracts a GGUF quantization label (e.g. `Q4_K_M`, `Q6_K`, `IQ4_XS`, `BF16`) from a filename.
pub fn infer_quant_from_filename(filename: &str) -> Option<String> {
    const KNOWN: &[&str] = &[
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S",
        "IQ3_M", "IQ4_XS", "IQ4_NL", "Q2_K_S", "Q2_K_L", "Q2_K", "Q3_K_XS", "Q3_K_S", "Q3_K_M",
        "Q3_K_L", "Q3_K_XL", "Q4_K_S", "Q4_K_M", "Q4_K_L", "Q4_K_XL", "Q4_0", "Q4_1", "Q5_K_S",
        "Q5_K_M", "Q5_K_L", "Q5_K_XL", "Q5_0", "Q5_1", "Q6_K_L", "Q6_K", "Q8_0", "BF16", "F16",
        "F32", "TQ1_0", "TQ2_0",
    ];
    let upper = filename.to_ascii_uppercase();
    for q in KNOWN {
        // Match bounded by non-alphanumeric separators (`.` `-` `_` start/end).
        let mut search_from = 0;
        while let Some(pos) = upper[search_from..].find(q) {
            let start = search_from + pos;
            let end = start + q.len();
            let left_ok = start == 0 || !upper.as_bytes()[start - 1].is_ascii_alphanumeric();
            let right_ok = end == upper.len() || !upper.as_bytes()[end].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return Some((*q).to_string());
            }
            search_from = start + 1;
        }
    }
    None
}

/// Approximate bits-per-weight for common GGUF quantizations (used for estimates).
pub fn bits_per_weight(quant: &str) -> f64 {
    let q = quant.to_ascii_uppercase();
    if q.starts_with("F32") {
        32.0
    } else if q.starts_with("F16") || q.starts_with("BF16") {
        16.0
    } else if q.starts_with("Q8") {
        8.5
    } else if q.starts_with("Q6") {
        6.56
    } else if q.starts_with("Q5") {
        5.65
    } else if q.starts_with("Q4") || q.starts_with("IQ4") {
        4.65
    } else if q.starts_with("Q3") || q.starts_with("IQ3") {
        3.6
    } else if q.starts_with("Q2") || q.starts_with("IQ2") {
        2.6
    } else if q.starts_with("TQ2") {
        2.06
    } else if q.starts_with("IQ1") || q.starts_with("TQ1") {
        1.75
    } else {
        4.8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_gguf() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // v3
        buf.extend_from_slice(&291u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&8u64.to_le_bytes()); // kv_count

        // 1: general.architecture = "llama"
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "llama");

        // 2: general.name = "Test-8B-Instruct"
        write_str(&mut buf, "general.name");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "Test-8B-Instruct");

        // 3: general.file_type = 15 (Q4_K_M)
        write_str(&mut buf, "general.file_type");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&15u32.to_le_bytes());

        // 4: llama.block_count = 32
        write_str(&mut buf, "llama.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&32u32.to_le_bytes());

        // 5: llama.context_length = 131072
        write_str(&mut buf, "llama.context_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&131_072u32.to_le_bytes());

        // 6: llama.embedding_length = 4096
        write_str(&mut buf, "llama.embedding_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4096u32.to_le_bytes());

        // 7: llama.attention.head_count = 32
        write_str(&mut buf, "llama.attention.head_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&32u32.to_le_bytes());

        // 8: llama.attention.head_count_kv = 8
        write_str(&mut buf, "llama.attention.head_count_kv");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());

        buf
    }

    #[test]
    fn parses_synthetic_gguf_v3_header() {
        let bytes = build_synthetic_gguf();
        let meta = parse_gguf_reader(&mut Cursor::new(bytes)).expect("valid gguf");
        assert_eq!(meta.version, 3);
        assert_eq!(meta.tensor_count, 291);
        assert_eq!(meta.architecture.as_deref(), Some("llama"));
        assert_eq!(meta.name.as_deref(), Some("Test-8B-Instruct"));
        assert_eq!(meta.quant_label.as_deref(), Some("Q4_K_M"));
        assert_eq!(meta.block_count, Some(32));
        assert_eq!(meta.context_length, Some(131_072));
        assert_eq!(meta.embedding_length, Some(4096));
        assert_eq!(meta.attention_head_count, Some(32));
        assert_eq!(meta.attention_head_count_kv, Some(8));
        assert!(meta.parameter_count.is_some());
        assert!(!meta.is_embedding_model);
        assert!(!meta.generates_audio);
        assert!(!meta.is_moe());
        assert_eq!(meta.moe_layer_count(), 0);
        assert_eq!(meta.estimated_moe_weight_fraction(), 0.0);
    }

    /// A TTS projector: `clip.has_gen_audio_encoder` (GGUF bool, type 7) marks audio generation.
    fn build_projector_gguf(generates_audio: bool) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "clip");
        write_str(&mut buf, GEN_AUDIO_ENCODER_KEY);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(generates_audio));
        buf
    }

    #[test]
    fn detects_audio_generation_projector() {
        let tts = parse_gguf_reader(&mut Cursor::new(build_projector_gguf(true))).unwrap();
        assert!(tts.generates_audio);
        let other = parse_gguf_reader(&mut Cursor::new(build_projector_gguf(false))).unwrap();
        assert!(!other.generates_audio);
    }

    #[test]
    fn parses_synthetic_moe_gguf_header() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&911u64.to_le_bytes());
        buf.extend_from_slice(&10u64.to_le_bytes());

        let push_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
            write_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_str(buf, v);
        };
        let push_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            write_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };

        push_str(&mut buf, "general.architecture", "qwen4exp");
        push_str(&mut buf, "general.name", "Qwen4-35B-A3B");
        push_u32(&mut buf, "qwen4exp.block_count", 41);
        push_u32(&mut buf, "qwen4exp.embedding_length", 2048);
        push_u32(&mut buf, "qwen4exp.attention.head_count", 16);
        push_u32(&mut buf, "qwen4exp.attention.head_count_kv", 2);
        push_u32(&mut buf, "qwen4exp.attention.key_length", 256);
        push_u32(&mut buf, "qwen4exp.expert_count", 256);
        push_u32(&mut buf, "qwen4exp.expert_used_count", 8);
        push_u32(&mut buf, "qwen4exp.expert_feed_forward_length", 512);

        let meta = parse_gguf_reader(&mut Cursor::new(buf)).expect("valid moe gguf");
        assert!(meta.is_moe());
        assert_eq!(meta.expert_count, Some(256));
        assert_eq!(meta.expert_used_count, Some(8));
        assert_eq!(meta.moe_layer_count(), 41);
        assert_eq!(meta.attention_key_length, Some(256));
        let frac = meta.estimated_moe_weight_fraction();
        assert!(
            frac > 0.85 && frac <= 0.96,
            "unexpected moe fraction {frac}"
        );
        let params = meta.parameter_count.expect("estimated moe params");
        assert!(
            params > 30_000_000_000 && params < 40_000_000_000,
            "params={params}"
        );
    }

    #[test]
    fn tensor_table_gives_exact_sizes_and_parameter_count() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes()); // tensors
        buf.extend_from_slice(&1u64.to_le_bytes()); // kv
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "nemotron_h_moe");
        let mut tensor = |name: &str, dims: &[u64], ty: u32| {
            write_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
        };
        tensor("token_embd.weight", &[4096, 1000], 8); // Q8_0: 34 bytes per 32
        tensor("blk.0.ffn_up_exps.weight", &[256, 512, 8], 1); // F16
        tensor("blk.0.attn_q.weight", &[4096, 4096], 0); // F32
        let meta = parse_gguf_reader(&mut Cursor::new(buf)).expect("gguf with tensors");
        let summary = meta.tensor_summary.as_ref().expect("summary");
        assert!(summary.complete);
        assert_eq!(summary.token_embd_bytes, 4096 * 1000 / 32 * 34);
        assert_eq!(summary.layers[0].experts, 256 * 512 * 8 * 2);
        assert_eq!(summary.layers[0].dense, 4096 * 4096 * 4);
        assert_eq!(
            meta.parameter_count,
            Some(4096 * 1000 + 256 * 512 * 8 + 4096 * 4096)
        );
        assert_eq!(meta.tensors.len(), 3);
    }

    #[test]
    fn hybrid_models_count_only_attention_layers_for_kv() {
        let header = |kv_count: u64| {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&kv_count.to_le_bytes());
            buf
        };
        let push_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
            write_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_str(buf, v);
        };
        let push_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            write_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };

        // Interval form: 48 layers, every 4th is full attention, 2 KV heads.
        let mut buf = header(4);
        push_str(&mut buf, "general.architecture", "qwen3next");
        push_u32(&mut buf, "qwen3next.block_count", 48);
        push_u32(&mut buf, "qwen3next.attention.head_count_kv", 2);
        push_u32(&mut buf, "qwen3next.full_attention_interval", 4);
        let meta = parse_gguf_reader(&mut Cursor::new(buf)).expect("interval gguf");
        assert_eq!(meta.full_attention_interval, Some(4));
        assert_eq!(meta.kv_head_layers(), 12 * 2);

        // Per-layer form: KV heads listed per layer, 0 for recurrent layers.
        let mut buf = header(3);
        push_str(&mut buf, "general.architecture", "jamba");
        push_u32(&mut buf, "jamba.block_count", 8);
        write_str(&mut buf, "jamba.attention.head_count_kv");
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&4u32.to_le_bytes()); // of u32
        buf.extend_from_slice(&8u64.to_le_bytes());
        for heads in [0u32, 0, 0, 8, 0, 0, 0, 8] {
            buf.extend_from_slice(&heads.to_le_bytes());
        }
        let meta = parse_gguf_reader(&mut Cursor::new(buf)).expect("per-layer gguf");
        assert_eq!(
            meta.kv_heads_per_layer.as_deref(),
            Some(&[0, 0, 0, 8, 0, 0, 0, 8][..])
        );
        assert_eq!(meta.attention_head_count_kv, Some(8));
        assert_eq!(meta.kv_head_layers(), 16);
    }

    #[test]
    fn infers_quant_labels_from_filenames() {
        assert_eq!(
            infer_quant_from_filename("Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            infer_quant_from_filename("deepseek-r1-distill-qwen-7b.IQ4_XS.gguf").as_deref(),
            Some("IQ4_XS")
        );
        assert_eq!(
            infer_quant_from_filename("nomic-embed-text-v1.5.f16.gguf").as_deref(),
            Some("F16")
        );
    }
}
