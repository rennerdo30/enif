use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_KEEP: usize = 32;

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
    pub vocab_size: Option<u32>,
    pub parameter_count: Option<u64>,
    pub is_embedding_model: bool,
    pub supports_vision: bool,
    pub has_chat_template: bool,
    pub split_count: Option<u32>,
    pub split_index: Option<u32>,
}

#[derive(Debug, Clone)]
enum ScalarValue {
    UInt(u64),
    Int(i64),
    Float(#[allow(dead_code)] f64),
    Bool(#[allow(dead_code)] bool),
    String(String),
    ArrayLen(u64),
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
    let quant_label = file_type.and_then(file_type_to_label).map(ToOwned::to_owned);

    let arch_get = |suffix: &str| -> Option<&ScalarValue> {
        let arch = architecture.as_deref()?;
        kv.get(&format!("{arch}.{suffix}"))
    };

    let block_count = arch_get("block_count").and_then(ScalarValue::as_u32);
    let context_length = arch_get("context_length").and_then(ScalarValue::as_u32);
    let embedding_length = arch_get("embedding_length").and_then(ScalarValue::as_u32);
    let attention_head_count = arch_get("attention.head_count").and_then(ScalarValue::as_u32);
    let attention_head_count_kv = arch_get("attention.head_count_kv")
        .and_then(ScalarValue::as_u32)
        .or(attention_head_count);
    let feed_forward_length = arch_get("feed_forward_length").and_then(ScalarValue::as_u32);

    let vocab_size = arch_get("vocab_size")
        .and_then(ScalarValue::as_u32)
        .or_else(|| {
            kv.get("tokenizer.ggml.tokens").and_then(|v| match *v {
                ScalarValue::ArrayLen(n) => u32::try_from(n).ok(),
                _ => None,
            })
        });

    let parameter_count = kv
        .get("general.parameter_count")
        .and_then(ScalarValue::as_u64)
        .or_else(|| {
            estimate_parameter_count(
                block_count,
                embedding_length,
                feed_forward_length,
                vocab_size,
            )
        });

    let arch_lower = architecture
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let is_embedding_model = matches!(
        arch_lower.as_str(),
        "bert" | "nomic-bert" | "jina-bert-v2" | "bge" | "roberta"
    ) || arch_get("pooling_type").is_some();

    let supports_vision = has_vision_key
        || arch_lower.contains("vl")
        || arch_lower.contains("clip")
        || arch_lower.contains("llava")
        || arch_lower.contains("mllama");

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
        vocab_size,
        parameter_count,
        is_embedding_model,
        supports_vision,
        has_chat_template,
        split_count,
        split_index,
    })
}

fn is_interesting_key(key: &str) -> bool {
    key.starts_with("general.")
        || key.starts_with("split.")
        || key == "tokenizer.chat_template"
        || key == "tokenizer.ggml.tokens"
        || key.ends_with(".block_count")
        || key.ends_with(".context_length")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".feed_forward_length")
        || key.ends_with(".vocab_size")
        || key.ends_with(".pooling_type")
}

fn estimate_parameter_count(
    blocks: Option<u32>,
    embed: Option<u32>,
    ffn: Option<u32>,
    vocab: Option<u32>,
) -> Option<u64> {
    let l = u64::from(blocks?);
    let d = u64::from(embed?);
    let f = u64::from(ffn.unwrap_or((embed? * 8) / 3));
    let v = u64::from(vocab.unwrap_or(32_000));
    // Standard transformer approximation: attention (~4*d^2) + SwiGLU FFN (~3*d*f) per layer + embeddings.
    let per_layer = 4 * d * d + 3 * d * f;
    let embeddings = 2 * v * d;
    Some(l * per_layer + embeddings)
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

fn fixed_type_width(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1),  // u8, i8, bool
        2 | 3 => Some(2),      // u16, i16
        4..=6 => Some(4),    // u32, i32, f32
        10..=12 => Some(8),  // u64, i64, f64
        _ => None,
    }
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
