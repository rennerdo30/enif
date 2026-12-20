use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use walkdir::WalkDir;

use crate::config::{BackendPreference, LoadPreset, ModelEngine};
use crate::gguf::{GgufMetadata, infer_quant_from_filename, parse_gguf_file};
use crate::onnx::{
    OnnxFamily, OnnxFileKind, OnnxSpeechModel, OnnxTask, classify_onnx_file, parakeet_quant_label,
};

/// Companion weights paired automatically with a modular diffusion model (FLUX, SD3.5, Z-Image, …).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SdModelComponents {
    pub vae_path: Option<PathBuf>,
    pub clip_l_path: Option<PathBuf>,
    pub clip_g_path: Option<PathBuf>,
    pub t5xxl_path: Option<PathBuf>,
    pub llm_path: Option<PathBuf>,
    /// Combined file size of paired companion weights.
    pub total_bytes: u64,
}

impl SdModelComponents {
    pub fn has_any(&self) -> bool {
        self.vae_path.is_some()
            || self.clip_l_path.is_some()
            || self.clip_g_path.is_some()
            || self.t5xxl_path.is_some()
            || self.llm_path.is_some()
    }
}

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("File is not a .gguf model: {0}")]
    NotGguf(PathBuf),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalModel {
    /// Stable API model identifier (e.g. `org/model-Q4_K_M` or filename stem).
    pub id: String,
    /// Human-friendly display name.
    pub display_name: String,
    /// Primary `.gguf` file path (first shard for multi-part GGUF models).
    pub path: PathBuf,
    /// All shard file paths (contains `path` as element 0).
    pub shard_paths: Vec<PathBuf>,
    /// Combined file size in bytes across all shards.
    pub total_bytes: u64,
    /// Last modification timestamp.
    pub modified_at: Option<DateTime<Utc>>,
    /// Quantization tag (`Q4_K_M`, `Q6_K`, etc.).
    pub quant: Option<String>,
    /// Parsed GGUF header metadata.
    pub metadata: Option<GgufMetadata>,
    /// Optional sibling multimodal projector (`mmproj*.gguf`) for vision models.
    pub mmproj_path: Option<PathBuf>,
    /// Optional Hugging Face `org/repo` derived from folder layout.
    pub source_repo: Option<String>,
    /// Size of `mmproj_path` in bytes (0 without a projector).
    #[serde(default)]
    pub mmproj_bytes: u64,
    /// Multi-token-prediction draft model (`mtp-*.gguf` next to the model or in an `MTP/` folder).
    #[serde(default)]
    pub draft_path: Option<PathBuf>,
    #[serde(default)]
    pub draft_bytes: u64,
    /// For model variants: the id of the model file this configuration is based on.
    #[serde(default)]
    pub variant_of: Option<String>,
    /// Inference engine that runs this model (`llama_cpp`, `whisper_cpp`, `stable_diffusion_cpp`).
    #[serde(default)]
    pub engine: ModelEngine,
    /// Companion VAE / text encoder weights for modular diffusion models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd_components: Option<SdModelComponents>,
    /// ONNX speech model description (family, voices, companion files) for the built-in ONNX engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onnx: Option<OnnxSpeechModel>,
}

/// Format label of ONNX models in model lists.
const ONNX_FORMAT_LABEL: &str = "ONNX";

impl LocalModel {
    pub fn architecture(&self) -> &str {
        if let Some(onnx) = &self.onnx {
            return match onnx.family {
                OnnxFamily::TinyVocaGerman | OnnxFamily::TinyVocaEnglish => "tiny-voca",
                OnnxFamily::Kokoro => "kokoro",
                OnnxFamily::ParakeetTdt => "parakeet-tdt",
            };
        }
        self.metadata
            .as_ref()
            .and_then(|m| m.architecture.as_deref())
            .unwrap_or("unknown")
    }

    pub fn quant_display(&self) -> &str {
        self.quant
            .as_deref()
            .or_else(|| {
                self.metadata
                    .as_ref()
                    .and_then(|m| m.quant_label.as_deref())
            })
            .unwrap_or(match self.engine {
                ModelEngine::Onnx => ONNX_FORMAT_LABEL,
                ModelEngine::Mlx => "MLX",
                _ => "GGUF",
            })
    }

    pub fn context_length(&self) -> Option<u32> {
        self.metadata.as_ref().and_then(|m| m.context_length)
    }

    pub fn block_count(&self) -> Option<u32> {
        self.metadata.as_ref().and_then(|m| m.block_count)
    }

    pub fn parameter_count(&self) -> Option<u64> {
        self.metadata.as_ref().and_then(|m| m.parameter_count)
    }

    pub fn task(&self, preset: &LoadPreset) -> &'static str {
        match self.engine {
            ModelEngine::WhisperCpp => "audio",
            ModelEngine::StableDiffusionCpp => "images",
            ModelEngine::Mlx => "chat",
            _ if self.is_transcription() => "audio",
            _ if self.is_speech() => "speech",
            _ if self.is_rerank() || preset.reranking => "rerank",
            _ if self.is_embedding() || preset.embeddings => "embeddings",
            _ => "chat",
        }
    }

    pub fn is_embedding(&self) -> bool {
        self.metadata.as_ref().is_some_and(|m| m.is_embedding_model)
    }

    pub fn is_rerank(&self) -> bool {
        self.metadata.as_ref().is_some_and(|m| m.is_rerank_model)
            || self.id.to_ascii_lowercase().contains("rerank")
    }

    /// Speech-to-text transcription model (`whisper.cpp` or ONNX transcription families such as Parakeet TDT).
    pub fn is_transcription(&self) -> bool {
        self.engine == ModelEngine::WhisperCpp
            || (self.engine == ModelEngine::Onnx
                && self
                    .onnx
                    .as_ref()
                    .is_some_and(|o| o.task == OnnxTask::Transcription))
    }

    /// Text-to-speech model (llama.cpp TTS: its projector generates audio; ONNX speech models).
    pub fn is_speech(&self) -> bool {
        self.onnx
            .as_ref()
            .is_some_and(|o| o.task == OnnxTask::Speech)
            || self.metadata.as_ref().is_some_and(|m| m.generates_audio)
    }

    /// Whether this model always runs on the CPU regardless of hardware or preset (tiny ONNX speech models).
    pub fn is_cpu_only(&self) -> bool {
        self.engine == ModelEngine::Onnx
            && !self.onnx.as_ref().is_some_and(OnnxSpeechModel::prefers_gpu)
    }

    /// Whether an ONNX model should run on GPU for `preset` and the installed ONNX runtime `backend`.
    /// On Windows, `Vulkan` maps to the DirectML execution provider (AMD / Intel / NVIDIA GPUs).
    pub fn onnx_uses_gpu(&self, preset: &LoadPreset, backend: BackendPreference) -> bool {
        let ep_ok = matches!(backend, BackendPreference::Cuda | BackendPreference::Metal)
            || (cfg!(target_os = "windows") && backend == BackendPreference::Vulkan);
        self.engine == ModelEngine::Onnx
            && self.onnx.as_ref().is_some_and(OnnxSpeechModel::prefers_gpu)
            && preset.gpu_layers != Some(0)
            && ep_ok
    }

    pub fn supports_vision(&self) -> bool {
        !self.is_speech()
            && (self.mmproj_path.is_some()
                || self.metadata.as_ref().is_some_and(|m| m.supports_vision))
    }

    pub fn is_moe(&self) -> bool {
        self.metadata.as_ref().is_some_and(GgufMetadata::is_moe)
    }

    pub fn expert_count(&self) -> Option<u32> {
        self.metadata.as_ref().and_then(|m| m.expert_count)
    }

    pub fn expert_used_count(&self) -> Option<u32> {
        self.metadata.as_ref().and_then(|m| m.expert_used_count)
    }
}

/// Returns true when a `.gguf` filename is a non-standalone auxiliary weight file
/// (vision `mmproj`, speculative/multi-token-prediction `mtp`, `imatrix`, or `vocab`).
pub fn is_auxiliary_gguf_filename(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    let stem = lower.strip_suffix(".gguf").unwrap_or(&lower);
    lower.contains("mmproj")
        || lower.contains("imatrix")
        || is_mtp_filename(file_name)
        || stem.starts_with("vocab-")
        || stem.starts_with("vocab_")
        || stem.ends_with("-vocab")
        || stem.ends_with("_vocab")
}

/// Adds the configured variants (named load configurations of a model file) as models of
/// their own. Variants of missing models and ids that clash with a real model are skipped.
pub fn with_variants(
    mut models: Vec<LocalModel>,
    variants: &[crate::config::ModelVariant],
) -> Vec<LocalModel> {
    let mut extra = Vec::new();
    for v in variants {
        let id = v.id.trim();
        if id.is_empty()
            || models
                .iter()
                .chain(extra.iter())
                .any(|m: &LocalModel| m.id == id)
        {
            continue;
        }
        if let Some(base) = models
            .iter()
            .find(|m| m.id == v.model && m.variant_of.is_none())
        {
            let mut variant = base.clone();
            variant.id = id.to_string();
            variant.display_name = v
                .display_name
                .clone()
                .filter(|n| !n.trim().is_empty())
                .unwrap_or_else(|| id.to_string());
            variant.variant_of = Some(base.id.clone());
            extra.push(variant);
        }
    }
    models.extend(extra);
    models.sort_by_key(|a| a.id.to_ascii_lowercase());
    models
}

/// `mtp-*.gguf` style draft files (multi-token prediction heads for speculative decoding).
pub fn is_mtp_filename(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    let stem = lower.strip_suffix(".gguf").unwrap_or(&lower);
    stem == "mtp"
        || stem.starts_with("mtp-")
        || stem.starts_with("mtp_")
        || stem.ends_with("-mtp")
        || stem.ends_with("_mtp")
        || stem.contains("-mtp-")
        || stem.contains("_mtp_")
}

/// Folder name that holds draft models next to a model (`MTP/`).
const DRAFT_DIR: &str = "mtp";

/// The auxiliary file for a model in `dir`: the same folder, then (for drafts) an `MTP/` child,
/// then each parent folder up to the scan root (repositories often keep projectors at their root
/// and quantizations in subfolders).
fn find_aux(
    map: &BTreeMap<PathBuf, PathBuf>,
    dir: &Path,
    root: &Path,
    child: Option<&str>,
) -> Option<PathBuf> {
    if let Some(found) = map.get(dir) {
        return Some(found.clone());
    }
    if let Some(child) = child
        && let Some((_, found)) = map.iter().find(|(d, _)| {
            d.parent() == Some(dir)
                && d.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case(child))
        })
    {
        return Some(found.clone());
    }
    // One level up covers repositories that keep quantizations in subfolders. Going further (or
    // to the models folder itself) would attach a stray projector to unrelated models.
    let parent = dir.parent()?;
    if dir == root || parent == root || !parent.starts_with(root) {
        return None;
    }
    map.get(parent).cloned()
}

fn file_len(path: Option<&PathBuf>) -> u64 {
    path.and_then(|p| std::fs::metadata(p).ok())
        .map_or(0, |m| m.len())
}

/// GGML magic header used by `whisper.cpp` `.bin` model files (`0x67676d6c` LE = `"lmgg"`).
const WHISPER_GGML_MAGIC: [u8; 4] = *b"lmgg";

fn is_whisper_ggml_file(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && magic == WHISPER_GGML_MAGIC
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SdAuxKind {
    Vae,
    ClipL,
    ClipG,
    T5xxl,
    Llm,
    Ignore,
}

fn classify_sd_aux(path: &Path, file_name_lower: &str) -> Option<SdAuxKind> {
    let parent_lower = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if parent_lower.contains("lora") || file_name_lower.contains("lora") {
        return Some(SdAuxKind::Ignore);
    }
    if parent_lower == "vae"
        || file_name_lower == "ae.safetensors"
        || file_name_lower == "ae.sft"
        || file_name_lower.contains("vae")
        || file_name_lower.contains("taef")
        || file_name_lower.contains("taesd")
    {
        return Some(SdAuxKind::Vae);
    }
    if file_name_lower.contains("clip_l") || file_name_lower.contains("clip-l") {
        return Some(SdAuxKind::ClipL);
    }
    if file_name_lower.contains("clip_g") || file_name_lower.contains("clip-g") {
        return Some(SdAuxKind::ClipG);
    }
    if file_name_lower.contains("t5xxl")
        || file_name_lower.contains("t5-xxl")
        || file_name_lower.starts_with("t5")
    {
        return Some(SdAuxKind::T5xxl);
    }
    if parent_lower == "text_encoders" || parent_lower == "clip" {
        if file_name_lower.contains("qwen")
            || file_name_lower.contains("llama")
            || file_name_lower.contains("gemma")
        {
            return Some(SdAuxKind::Llm);
        }
        return Some(SdAuxKind::Ignore);
    }
    None
}

fn looks_like_diffusion_gguf(path: &Path, stem_lower: &str, meta: Option<&GgufMetadata>) -> bool {
    let in_sd_folder = path.ancestors().take(3).any(|a| {
        a.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            let l = n.to_ascii_lowercase();
            l == "diffusion_models" || l == "unet" || l == "image_models" || l == "checkpoints"
        })
    });
    if in_sd_folder {
        return true;
    }
    if let Some(arch) = meta.and_then(|m| m.architecture.as_deref()) {
        let a = arch.to_ascii_lowercase();
        if a.contains("flux")
            || a.contains("sdxl")
            || a.contains("sd3")
            || a.contains("wan")
            || a.contains("chroma")
            || a.contains("diffusion")
        {
            return true;
        }
    }
    // Diffusion GGUFs (e.g. FLUX / Z-Image / SD3.5) have no LLM vocab/context metadata.
    let no_llm_meta = meta.is_none_or(|m| m.vocab_size.is_none() && m.context_length.is_none());
    no_llm_meta
        && (stem_lower.contains("flux")
            || stem_lower.contains("sdxl")
            || stem_lower.contains("sd3")
            || stem_lower.contains("z-image")
            || stem_lower.contains("z_image")
            || stem_lower.contains("qwen-image")
            || stem_lower.contains("chroma"))
}

fn pair_sd_components(
    aux_by_dir: &BTreeMap<PathBuf, Vec<(SdAuxKind, PathBuf)>>,
    dir: &Path,
    root: &Path,
) -> Option<SdModelComponents> {
    let mut comp = SdModelComponents::default();
    let mut search_dirs = vec![dir.to_path_buf()];
    if let Some(parent) = dir.parent()
        && dir != root
        && parent.starts_with(root)
    {
        search_dirs.push(parent.to_path_buf());
        for sub in ["vae", "text_encoders", "clip"] {
            search_dirs.push(parent.join(sub));
        }
    }
    for sub in ["vae", "text_encoders", "clip"] {
        search_dirs.push(dir.join(sub));
    }

    for d in search_dirs {
        let Some(entries) = aux_by_dir.get(&d) else {
            continue;
        };
        for (kind, path) in entries {
            match kind {
                SdAuxKind::Vae if comp.vae_path.is_none() => comp.vae_path = Some(path.clone()),
                SdAuxKind::ClipL if comp.clip_l_path.is_none() => {
                    comp.clip_l_path = Some(path.clone())
                }
                SdAuxKind::ClipG if comp.clip_g_path.is_none() => {
                    comp.clip_g_path = Some(path.clone())
                }
                SdAuxKind::T5xxl if comp.t5xxl_path.is_none() => {
                    comp.t5xxl_path = Some(path.clone())
                }
                SdAuxKind::Llm if comp.llm_path.is_none() => comp.llm_path = Some(path.clone()),
                _ => {}
            }
        }
    }
    if !comp.has_any() {
        return None;
    }
    comp.total_bytes = file_len(comp.vae_path.as_ref())
        + file_len(comp.clip_l_path.as_ref())
        + file_len(comp.clip_g_path.as_ref())
        + file_len(comp.t5xxl_path.as_ref())
        + file_len(comp.llm_path.as_ref());
    Some(comp)
}

const MLX_TOKENIZER_FILES: &[&str] = &[
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "spiece.model",
];

const MLX_COMPANION_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "spiece.model",
    "generation_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
];

struct MlxDirInfo {
    model_type: String,
    quant: Option<String>,
    context_length: Option<u32>,
    block_count: Option<u32>,
    head_count: Option<u32>,
    head_count_kv: Option<u32>,
    head_dim: Option<u32>,
    embedding_length: Option<u32>,
    supports_vision: bool,
}

fn inspect_mlx_dir(dir: &Path) -> Option<MlxDirInfo> {
    let config_path = dir.join("config.json");
    if !config_path.is_file() {
        return None;
    }
    let raw = std::fs::read_to_string(&config_path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let obj = val.as_object()?;

    let model_type = obj
        .get("model_type")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();

    let quant_obj = obj
        .get("quantization")
        .or_else(|| obj.get("quantization_config"))
        .and_then(|v| v.as_object());

    // Reject diffusers components / pipelines (e.g. UNet2DConditionModel, FluxTransformer2DModel).
    if let Some(class_name) = obj.get("_class_name").and_then(|v| v.as_str())
        && (matches!(
            class_name,
            "UNet2DConditionModel" | "FluxTransformer2DModel" | "SD3Transformer2DModel"
        ) || (quant_obj.is_none()
            && (class_name.ends_with("Pipeline") || class_name.ends_with("Model"))))
    {
        return None;
    }

    let has_tokenizer = MLX_TOKENIZER_FILES
        .iter()
        .any(|name| dir.join(name).is_file());
    if quant_obj.is_none() && !has_tokenizer {
        return None;
    }

    let dir_name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let quant = quant_obj
        .and_then(|q| q.get("bits").and_then(|v| v.as_u64()))
        .map(|bits| format!("MLX-{bits}bit"))
        .or_else(|| {
            for (needle, label) in [
                ("2bit", "MLX-2bit"),
                ("3bit", "MLX-3bit"),
                ("4bit", "MLX-4bit"),
                ("6bit", "MLX-6bit"),
                ("8bit", "MLX-8bit"),
                ("bf16", "MLX-BF16"),
                ("fp16", "MLX-FP16"),
                ("fp32", "MLX-FP32"),
            ] {
                if dir_name.contains(needle) {
                    return Some(label.to_string());
                }
            }
            match obj
                .get("torch_dtype")
                .or_else(|| obj.get("dtype"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
            {
                Some("float16" | "fp16" | "half") => Some("MLX-FP16".to_string()),
                Some("bfloat16" | "bf16") => Some("MLX-BF16".to_string()),
                Some("float32" | "fp32" | "float") => Some("MLX-FP32".to_string()),
                _ => None,
            }
        })
        .or_else(|| Some("MLX".to_string()));

    let u32_field = |key: &str| {
        obj.get(key)
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok())
    };
    let text_cfg = obj.get("text_config").and_then(|v| v.as_object());
    let u32_nested = |key: &str| {
        u32_field(key).or_else(|| {
            text_cfg
                .and_then(|tc| tc.get(key))
                .and_then(|v| v.as_u64())
                .and_then(|n| u32::try_from(n).ok())
        })
    };

    let has_vision_config = obj.get("vision_config").is_some_and(|v| v.is_object());
    let model_type_lc = model_type.to_ascii_lowercase();
    let supports_vision = has_vision_config
        || model_type_lc.contains("vl")
        || model_type_lc.contains("llava")
        || model_type_lc.contains("pixtral")
        || obj
            .get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| {
                arr.iter().filter_map(|v| v.as_str()).any(|a| {
                    let lc = a.to_ascii_lowercase();
                    lc.contains("forconditionalgeneration") || lc.contains("vision")
                })
            });

    Some(MlxDirInfo {
        model_type,
        quant,
        context_length: u32_nested("max_position_embeddings"),
        block_count: u32_nested("num_hidden_layers"),
        head_count: u32_nested("num_attention_heads"),
        head_count_kv: u32_nested("num_key_value_heads"),
        head_dim: u32_nested("head_dim"),
        embedding_length: u32_nested("hidden_size"),
        supports_vision,
    })
}

/// Scans one or more directories recursively for `.gguf` (LLM / diffusion), Whisper GGML `.bin`,
/// MLX safetensors model folders, Stable Diffusion `.safetensors` / `.ckpt`, and ONNX speech models,
/// grouping multi-part shards and pairing companion projectors, drafts, VAEs, and text encoders automatically.
pub fn scan_model_directories(dirs: &[PathBuf]) -> Vec<LocalModel> {
    let mut gguf_files: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut whisper_files: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut sd_files: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut onnx_files: Vec<(PathBuf, PathBuf, OnnxSpeechModel)> = Vec::new();
    let mut mmproj_by_dir: BTreeMap<PathBuf, PathBuf> = BTreeMap::new();
    let mut draft_by_dir: BTreeMap<PathBuf, PathBuf> = BTreeMap::new();
    let mut sd_aux_by_dir: BTreeMap<PathBuf, Vec<(SdAuxKind, PathBuf)>> = BTreeMap::new();
    let mut mlx_dir_cache: BTreeMap<PathBuf, Option<MlxDirInfo>> = BTreeMap::new();
    let mut mlx_shards_by_dir: BTreeMap<(PathBuf, PathBuf), Vec<PathBuf>> = BTreeMap::new();

    for root in dirs {
        if !root.exists() {
            continue;
        }
        for entry in WalkDir::new(root)
            .follow_links(true)
            .max_depth(6)
            .into_iter()
            .filter_entry(|e| {
                if e.depth() == 0 {
                    return true;
                }
                let name = e.file_name().to_string_lossy();
                !name.starts_with(".enif-incoming-")
                    && !name.starts_with(".enif-convert-")
                    && name != "hf-sources"
            })
            .flatten()
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.into_path();
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            let file_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();

            match ext.as_str() {
                "gguf" => {
                    if file_name.contains("mmproj") {
                        if let Some(parent) = path.parent() {
                            mmproj_by_dir.insert(parent.to_path_buf(), path);
                        }
                        continue;
                    }
                    if is_mtp_filename(&file_name) {
                        if let Some(parent) = path.parent() {
                            draft_by_dir.insert(parent.to_path_buf(), path);
                        }
                        continue;
                    }
                    if is_auxiliary_gguf_filename(&file_name) {
                        continue;
                    }
                    if let Some(kind) = classify_sd_aux(&path, &file_name) {
                        if kind != SdAuxKind::Ignore
                            && let Some(parent) = path.parent()
                        {
                            sd_aux_by_dir
                                .entry(parent.to_path_buf())
                                .or_default()
                                .push((kind, path));
                        }
                        continue;
                    }
                    gguf_files.push((root.clone(), path));
                }
                "bin" => {
                    if is_whisper_ggml_file(&path) {
                        whisper_files.push((root.clone(), path));
                    }
                }
                "safetensors" | "sft" | "ckpt" => {
                    if ext == "safetensors"
                        && let Some(parent) = path.parent()
                    {
                        let parent_buf = parent.to_path_buf();
                        let is_mlx = mlx_dir_cache
                            .entry(parent_buf.clone())
                            .or_insert_with(|| inspect_mlx_dir(&parent_buf))
                            .is_some();
                        if is_mlx {
                            mlx_shards_by_dir
                                .entry((root.clone(), parent_buf))
                                .or_default()
                                .push(path);
                            continue;
                        }
                    }
                    if let Some(kind) = classify_sd_aux(&path, &file_name) {
                        if kind != SdAuxKind::Ignore
                            && let Some(parent) = path.parent()
                        {
                            sd_aux_by_dir
                                .entry(parent.to_path_buf())
                                .or_default()
                                .push((kind, path));
                        }
                        continue;
                    }
                    if ext != "sft" {
                        sd_files.push((root.clone(), path));
                    }
                }
                "onnx" => match classify_onnx_file(&path) {
                    OnnxFileKind::Speech(model) => onnx_files.push((root.clone(), path, *model)),
                    OnnxFileKind::Incomplete(missing) => tracing::warn!(
                        "ONNX speech model {} is missing its {missing}; it is not listed",
                        path.display()
                    ),
                    OnnxFileKind::Companion | OnnxFileKind::Unknown => {}
                },
                _ => {}
            }
        }
    }

    // Group shards by (parent_dir, base_stem).
    type ShardEntry = (PathBuf, PathBuf, Option<u32>);
    let mut groups: BTreeMap<(PathBuf, String), Vec<ShardEntry>> = BTreeMap::new();
    for (root, path) in gguf_files {
        let parent = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(PathBuf::new);
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        let (base_stem, shard_idx) = parse_shard_stem(&stem);
        groups
            .entry((parent, base_stem))
            .or_default()
            .push((root, path, shard_idx));
    }

    let mut models = Vec::with_capacity(groups.len());
    for ((parent, base_stem), mut items) in groups {
        items.sort_by_key(|(_, p, idx)| (idx.unwrap_or(0), p.clone()));
        let (root, primary_path, _) = items[0].clone();
        let shard_paths: Vec<PathBuf> = items.iter().map(|(_, p, _)| p.clone()).collect();
        let total_bytes: u64 = shard_paths
            .iter()
            .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
            .sum();
        let modified_at = std::fs::metadata(&primary_path)
            .ok()
            .and_then(|m| m.modified().ok())
            .map(DateTime::<Utc>::from);

        let mut metadata = parse_gguf_file(&primary_path).ok();
        let quant = metadata
            .as_ref()
            .and_then(|m| m.quant_label.clone())
            .or_else(|| infer_quant_from_filename(&base_stem));

        let source_repo = infer_repo_from_relpath(&root, &primary_path);
        let id = match &source_repo {
            Some(repo) => format!("{repo}/{base_stem}"),
            None => base_stem.clone(),
        };
        let display_name = metadata
            .as_ref()
            .and_then(|m| m.name.clone())
            .filter(|n| !n.trim().is_empty())
            .unwrap_or_else(|| base_stem.clone());

        let mmproj_path = find_aux(&mmproj_by_dir, &parent, &root, None);
        // A TTS model is a text model whose projector generates audio; only the projector says so.
        if let (Some(meta), Some(proj)) = (metadata.as_mut(), mmproj_path.as_ref()) {
            meta.generates_audio = parse_gguf_file(proj).is_ok_and(|p| p.generates_audio);
        }
        let draft_path = find_aux(&draft_by_dir, &parent, &root, Some(DRAFT_DIR));
        let engine = if looks_like_diffusion_gguf(
            &primary_path,
            &base_stem.to_ascii_lowercase(),
            metadata.as_ref(),
        ) {
            ModelEngine::StableDiffusionCpp
        } else {
            ModelEngine::LlamaCpp
        };
        let sd_components = if engine == ModelEngine::StableDiffusionCpp {
            pair_sd_components(&sd_aux_by_dir, &parent, &root)
        } else {
            None
        };

        models.push(LocalModel {
            id,
            display_name,
            path: primary_path,
            shard_paths,
            total_bytes,
            modified_at,
            quant,
            metadata,
            mmproj_bytes: file_len(mmproj_path.as_ref()),
            draft_bytes: file_len(draft_path.as_ref()),
            variant_of: None,
            mmproj_path,
            draft_path,
            source_repo,
            engine,
            sd_components,
            onnx: None,
        });
    }

    // Whisper GGML `.bin` models.
    for (root, path) in whisper_files {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("whisper")
            .to_string();
        let total_bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
        let modified_at = std::fs::metadata(&path)
            .ok()
            .and_then(|m| m.modified().ok())
            .map(DateTime::<Utc>::from);
        let source_repo = infer_repo_from_relpath(&root, &path);
        let id = match &source_repo {
            Some(repo) => format!("{repo}/{stem}"),
            None => stem.clone(),
        };
        let quant = infer_quant_from_filename(&stem).or_else(|| Some("GGML".to_string()));
        models.push(LocalModel {
            id,
            display_name: stem,
            path: path.clone(),
            shard_paths: vec![path],
            total_bytes,
            modified_at,
            quant,
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo,
            engine: ModelEngine::WhisperCpp,
            sd_components: None,
            onnx: None,
        });
    }

    // MLX safetensors model directories (must have config.json + shards).
    for ((root, dir), mut shard_paths) in mlx_shards_by_dir {
        let Some(Some(info)) = mlx_dir_cache.get(&dir) else {
            continue;
        };
        shard_paths.sort();
        let shard_bytes: u64 = shard_paths
            .iter()
            .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
            .sum();
        let companion_bytes: u64 = MLX_COMPANION_FILES
            .iter()
            .filter_map(|name| std::fs::metadata(dir.join(name)).ok().map(|m| m.len()))
            .sum();
        let total_bytes = shard_bytes.saturating_add(companion_bytes);
        let modified_at = shard_paths
            .iter()
            .chain(std::iter::once(&dir.join("config.json")))
            .filter_map(|p| std::fs::metadata(p).ok()?.modified().ok())
            .max()
            .map(DateTime::<Utc>::from);
        let dir_name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("mlx-model")
            .to_string();
        let source_repo = infer_repo_from_relpath(&root, &dir.join("config.json"));
        let id = match &source_repo {
            Some(repo) if repo.rsplit('/').next() == Some(dir_name.as_str()) => repo.clone(),
            Some(repo) => format!("{repo}/{dir_name}"),
            None => dir_name.clone(),
        };
        let metadata = Some(GgufMetadata {
            version: 0,
            tensor_count: 0,
            kv_count: 0,
            architecture: Some(info.model_type.clone()),
            name: Some(dir_name.clone()),
            author: None,
            file_type: None,
            quant_label: info.quant.clone(),
            block_count: info.block_count,
            context_length: info.context_length,
            embedding_length: info.embedding_length,
            attention_head_count: info.head_count,
            attention_head_count_kv: info.head_count_kv,
            feed_forward_length: None,
            attention_key_length: info.head_dim,
            attention_value_length: info.head_dim,
            expert_count: None,
            expert_used_count: None,
            expert_feed_forward_length: None,
            expert_shared_feed_forward_length: None,
            leading_dense_block_count: None,
            vocab_size: None,
            parameter_count: None,
            is_embedding_model: false,
            is_rerank_model: false,
            supports_vision: info.supports_vision,
            has_chat_template: dir.join("tokenizer_config.json").is_file()
                || dir.join("chat_template.jinja").is_file(),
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
        models.push(LocalModel {
            id,
            display_name: dir_name,
            path: dir,
            shard_paths,
            total_bytes,
            modified_at,
            quant: info.quant.clone(),
            metadata,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo,
            engine: ModelEngine::Mlx,
            sd_components: None,
            onnx: None,
        });
    }

    // Stable Diffusion / FLUX `.safetensors` and `.ckpt` models.
    for (root, path) in sd_files {
        let parent = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(PathBuf::new);
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("diffusion")
            .to_string();
        let total_bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
        let modified_at = std::fs::metadata(&path)
            .ok()
            .and_then(|m| m.modified().ok())
            .map(DateTime::<Utc>::from);
        let source_repo = infer_repo_from_relpath(&root, &path);
        let id = match &source_repo {
            Some(repo) => format!("{repo}/{stem}"),
            None => stem.clone(),
        };
        let quant = infer_quant_from_filename(&stem).or_else(|| {
            path.extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_uppercase)
        });
        let sd_components = pair_sd_components(&sd_aux_by_dir, &parent, &root);
        models.push(LocalModel {
            id,
            display_name: stem,
            path: path.clone(),
            shard_paths: vec![path],
            total_bytes,
            modified_at,
            quant,
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo,
            engine: ModelEngine::StableDiffusionCpp,
            sd_components,
            onnx: None,
        });
    }

    // ONNX speech models (paired with their companions).
    for (root, path, onnx) in onnx_files {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("speech")
            .to_string();
        let total_bytes = std::fs::metadata(&path).map_or(0, |m| m.len()) + onnx.companion_bytes;
        let modified_at = std::fs::metadata(&path)
            .ok()
            .and_then(|m| m.modified().ok())
            .map(DateTime::<Utc>::from);
        let logical_path = path
            .parent()
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("onnx"))
            })
            .and_then(Path::parent)
            .map(|grandparent| grandparent.join(path.file_name().unwrap_or_default()));
        let source_repo = infer_repo_from_relpath(&root, logical_path.as_deref().unwrap_or(&path));
        let (id, display_name, quant) = if onnx.family == OnnxFamily::ParakeetTdt {
            let base_name = source_repo
                .as_deref()
                .and_then(|r| r.rsplit('/').next())
                .or_else(|| {
                    let parent = path.parent()?;
                    if parent == root {
                        None
                    } else {
                        parent.file_name().and_then(|n| n.to_str())
                    }
                })
                .unwrap_or(if onnx.multilingual == Some(false) {
                    "parakeet-tdt-0.6b-v2"
                } else {
                    "parakeet-tdt-0.6b-v3"
                })
                .to_string();
            let quant_label =
                parakeet_quant_label(&path).unwrap_or_else(|| ONNX_FORMAT_LABEL.to_string());
            let variant_stem = format!("{base_name}-{quant_label}");
            let id = match &source_repo {
                Some(repo) => format!("{repo}/{variant_stem}"),
                None => variant_stem,
            };
            (id, base_name, Some(quant_label))
        } else {
            let base_name = source_repo
                .as_deref()
                .and_then(|r| r.rsplit('/').next())
                .or_else(|| {
                    let parent = logical_path.as_deref().unwrap_or(&path).parent()?;
                    if parent == root {
                        None
                    } else {
                        parent.file_name().and_then(|n| n.to_str())
                    }
                });
            let variant_tag = infer_onnx_variant_tag(&stem, onnx.family);
            let stem_lower = stem.to_ascii_lowercase();
            let (id_name, display_name) = if stem_lower == "model" {
                let n = base_name.unwrap_or(&stem).to_string();
                (n.clone(), n)
            } else if let Some(rest) = stem_lower.strip_prefix("model_") {
                let suffix = variant_tag
                    .map(str::to_string)
                    .unwrap_or_else(|| rest.to_string());
                match base_name {
                    Some(base) => (format!("{base}-{suffix}"), format!("{base} ({suffix})")),
                    None => (stem.clone(), stem),
                }
            } else {
                (stem.clone(), stem)
            };
            let id = match &source_repo {
                Some(repo) => format!("{repo}/{id_name}"),
                None => id_name,
            };
            let quant = variant_tag
                .map(str::to_string)
                .or_else(|| Some(ONNX_FORMAT_LABEL.to_string()));
            (id, display_name, quant)
        };
        models.push(LocalModel {
            id,
            display_name,
            path: path.clone(),
            shard_paths: vec![path],
            total_bytes,
            modified_at,
            quant,
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo,
            engine: ModelEngine::Onnx,
            sd_components: None,
            onnx: Some(onnx),
        });
    }

    models.sort_by_key(|a| a.id.to_ascii_lowercase());
    models
}

/// Imports a standalone `.gguf` file into `models_dir` (by copying if `copy == true`) and returns
/// its parsed [`LocalModel`] record.
pub fn import_local_gguf(
    source: &Path,
    models_dir: &Path,
    copy: bool,
) -> Result<LocalModel, ModelError> {
    let ext = source
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let engine = match ext.as_str() {
        "gguf" => ModelEngine::LlamaCpp,
        "bin" if is_whisper_ggml_file(source) => ModelEngine::WhisperCpp,
        "safetensors" | "ckpt" => ModelEngine::StableDiffusionCpp,
        _ => return Err(ModelError::NotGguf(source.to_path_buf())),
    };

    let final_path = if copy {
        let imported_dir = models_dir.join("imported");
        std::fs::create_dir_all(&imported_dir)?;
        let file_name = source
            .file_name()
            .ok_or_else(|| ModelError::NotGguf(source.to_path_buf()))?;
        let dest = imported_dir.join(file_name);
        if dest != source {
            std::fs::copy(source, &dest)?;
        }
        dest
    } else {
        source.to_path_buf()
    };

    let stem = final_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    let total_bytes = std::fs::metadata(&final_path)?.len();
    let modified_at = std::fs::metadata(&final_path)
        .ok()
        .and_then(|m| m.modified().ok())
        .map(DateTime::<Utc>::from);
    let metadata = if engine == ModelEngine::LlamaCpp {
        parse_gguf_file(&final_path).ok()
    } else {
        None
    };
    let engine = if engine == ModelEngine::LlamaCpp
        && looks_like_diffusion_gguf(&final_path, &stem.to_ascii_lowercase(), metadata.as_ref())
    {
        ModelEngine::StableDiffusionCpp
    } else {
        engine
    };
    let quant = metadata
        .as_ref()
        .and_then(|m| m.quant_label.clone())
        .or_else(|| infer_quant_from_filename(&stem));
    let display_name = metadata
        .as_ref()
        .and_then(|m| m.name.clone())
        .filter(|n| !n.trim().is_empty())
        .unwrap_or_else(|| stem.clone());

    Ok(LocalModel {
        id: stem,
        display_name,
        path: final_path.clone(),
        shard_paths: vec![final_path],
        total_bytes,
        modified_at,
        quant,
        metadata,
        mmproj_path: None,
        mmproj_bytes: 0,
        draft_path: None,
        draft_bytes: 0,
        variant_of: None,
        source_repo: None,
        engine,
        sd_components: None,
        onnx: None,
    })
}

/// Returns the base name, one-based index and declared part count of a split GGUF.
pub fn gguf_shard(stem: &str) -> Option<(&str, u32, u32)> {
    let (prefix, total) = stem.rsplit_once("-of-")?;
    let (base, index) = prefix.rsplit_once('-')?;
    if [index, total]
        .iter()
        .any(|s| s.len() != 5 || !s.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    Some((base, index.parse().ok()?, total.parse().ok()?))
}

fn parse_shard_stem(stem: &str) -> (String, Option<u32>) {
    match gguf_shard(stem) {
        Some((base, idx, _)) => (base.to_string(), Some(idx)),
        None => (stem.to_string(), None),
    }
}

fn infer_onnx_variant_tag(stem: &str, family: OnnxFamily) -> Option<&'static str> {
    let lower = stem.to_ascii_lowercase();
    if lower == "model_q8f16" || lower.ends_with("_q8f16") || lower.ends_with("-q8f16") {
        return Some("Q8F16");
    }
    if lower == "model_quantized"
        || lower.ends_with("_quantized")
        || lower.ends_with("-quantized")
        || lower.ends_with("_int8")
        || lower.ends_with("-int8")
    {
        return Some("INT8");
    }
    if lower == "model_uint8f16" || lower.ends_with("_uint8f16") || lower.ends_with("-uint8f16") {
        return Some("UINT8F16");
    }
    if lower == "model_uint8" || lower.ends_with("_uint8") || lower.ends_with("-uint8") {
        return Some("UINT8");
    }
    if lower == "model_q4f16" || lower.ends_with("_q4f16") || lower.ends_with("-q4f16") {
        return Some("Q4F16");
    }
    if lower == "model_q4" || lower.ends_with("_q4") || lower.ends_with("-q4") {
        return Some("Q4");
    }
    if lower == "model_fp16" || lower.ends_with("_fp16") || lower.ends_with("-fp16") {
        return Some("FP16");
    }
    if lower == "model" && family == OnnxFamily::Kokoro {
        return Some("FP32");
    }
    None
}

fn infer_repo_from_relpath(root: &Path, file: &Path) -> Option<String> {
    let rel = file.strip_prefix(root).ok()?;
    let components: Vec<String> = rel
        .parent()?
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(ToOwned::to_owned))
        .collect();
    if components.len() >= 2 {
        Some(format!("{}/{}", components[0], components[1]))
    } else {
        None
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;
    let b = bytes as f64;
    if b >= TIB {
        format!("{:.2} TiB", b / TIB)
    } else if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.0} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub fn format_params(params: u64) -> String {
    if params >= 1_000_000_000 {
        let b = params as f64 / 1_000_000_000.0;
        if b >= 10.0 {
            format!("{b:.0}B")
        } else {
            format!("{b:.1}B")
        }
    } else if params >= 1_000_000 {
        format!("{:.0}M", params as f64 / 1_000_000.0)
    } else {
        format!("{params}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_multipart_shards() {
        let (base, idx) = parse_shard_stem("Llama-3.3-70B-Q4_K_M-00002-of-00004");
        assert_eq!(base, "Llama-3.3-70B-Q4_K_M");
        assert_eq!(idx, Some(2));

        let (single, idx2) = parse_shard_stem("Qwen2.5-7B-Q4_K_M");
        assert_eq!(single, "Qwen2.5-7B-Q4_K_M");
        assert_eq!(idx2, None);
    }

    #[test]
    fn scans_temp_model_directory() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let repo_dir = tmp.path().join("bartowski").join("Demo-7B-GGUF");
        std::fs::create_dir_all(&repo_dir).unwrap();
        std::fs::write(
            repo_dir.join("Demo-7B-Q4_K_M-00001-of-00002.gguf"),
            b"not-gguf",
        )
        .unwrap();
        std::fs::write(
            repo_dir.join("Demo-7B-Q4_K_M-00002-of-00002.gguf"),
            b"part2",
        )
        .unwrap();
        std::fs::write(repo_dir.join("mmproj-model-f16.gguf"), b"proj").unwrap();
        std::fs::write(repo_dir.join("mtp-Qwen4-35B-A3B-BF16.gguf"), b"mtp").unwrap();

        let models = scan_model_directories(&[tmp.path().to_path_buf()]);
        assert_eq!(models.len(), 1);
        assert!(is_auxiliary_gguf_filename("mtp-Qwen4-35B-A3B-BF16.gguf"));
        assert!(!is_auxiliary_gguf_filename("Qwen4-35B-A3B-Q4_K_M.gguf"));
        assert_eq!(models[0].shard_paths.len(), 2);
        assert_eq!(models[0].total_bytes, 13);
        assert_eq!(models[0].quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(
            models[0].source_repo.as_deref(),
            Some("bartowski/Demo-7B-GGUF")
        );
        assert!(models[0].mmproj_path.is_some());
        assert_eq!(models[0].mmproj_bytes, 4);
        assert!(
            models[0].draft_path.is_some(),
            "mtp file next to the model is the draft"
        );
    }

    /// Minimal GGUF v3 header with string and bool keys (no tensors).
    fn gguf_header(strings: &[(&str, &str)], bools: &[(&str, bool)]) -> Vec<u8> {
        let put_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let mut buf = b"GGUF".to_vec();
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&((strings.len() + bools.len()) as u64).to_le_bytes());
        for (k, v) in strings {
            put_str(&mut buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            put_str(&mut buf, v);
        }
        for (k, v) in bools {
            put_str(&mut buf, k);
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.push(u8::from(*v));
        }
        buf
    }

    #[test]
    fn audio_generating_projector_makes_a_speech_model() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let tts = tmp.path().join("ggml-org").join("ZONOS3-Mini-GGUF");
        let vision = tmp.path().join("ggml-org").join("Vision-GGUF");
        for (dir, audio) in [(&tts, true), (&vision, false)] {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(
                dir.join("model-Q8_0.gguf"),
                gguf_header(&[("general.architecture", "zonos3")], &[]),
            )
            .unwrap();
            std::fs::write(
                dir.join("mmproj-model-F32.gguf"),
                gguf_header(
                    &[("general.architecture", "clip")],
                    &[("clip.has_gen_audio_encoder", audio)],
                ),
            )
            .unwrap();
        }
        let models = scan_model_directories(&[tmp.path().to_path_buf()]);
        let preset = crate::LoadPreset::default();
        let tts_model = models.iter().find(|m| m.id.contains("ZONOS3")).unwrap();
        assert!(tts_model.is_speech());
        assert!(!tts_model.supports_vision());
        assert_eq!(tts_model.task(&preset), "speech");
        let vision_model = models.iter().find(|m| m.id.contains("Vision")).unwrap();
        assert!(!vision_model.is_speech());
        assert!(vision_model.supports_vision());
        assert_eq!(vision_model.task(&preset), "chat");
    }

    #[test]
    fn variants_become_models_of_their_own() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("Base-Q8_0.gguf"), b"weights").unwrap();
        let models = scan_model_directories(&[tmp.path().to_path_buf()]);
        let variants = vec![
            crate::config::ModelVariant {
                id: "Base-Q8_0-MoECache".into(),
                model: "Base-Q8_0".into(),
                display_name: Some("Base (MoE cache)".into()),
            },
            crate::config::ModelVariant {
                id: "Base-Q8_0".into(),
                model: "Base-Q8_0".into(),
                display_name: None,
            },
            crate::config::ModelVariant {
                id: "orphan".into(),
                model: "missing".into(),
                display_name: None,
            },
        ];
        let all = with_variants(models, &variants);
        assert_eq!(all.len(), 2, "clashing and orphaned variants are skipped");
        let v = all.iter().find(|m| m.id == "Base-Q8_0-MoECache").unwrap();
        assert_eq!(v.variant_of.as_deref(), Some("Base-Q8_0"));
        assert_eq!(v.display_name, "Base (MoE cache)");
        assert_eq!(
            v.path,
            all.iter().find(|m| m.id == "Base-Q8_0").unwrap().path
        );
    }

    #[test]
    fn finds_projectors_in_parent_folders_and_drafts_in_mtp_folders() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("unsloth").join("Qwen4-35B-A3B-GGUF");
        let quant = repo.join("UD-Q8_K_XL");
        std::fs::create_dir_all(quant.join("MTP")).unwrap();
        std::fs::write(repo.join("mmproj-F16.gguf"), b"projector").unwrap();
        std::fs::write(quant.join("Qwen4-35B-A3B-UD-Q8_K_XL.gguf"), b"weights").unwrap();
        std::fs::write(quant.join("MTP").join("mtp-Qwen4-35B-A3B.gguf"), b"draft").unwrap();
        // A projector outside the scan root must not be picked up.
        let other = tempfile::tempdir().unwrap();
        std::fs::write(other.path().join("mmproj-other.gguf"), b"x").unwrap();
        // Nor a stray one in the models folder or an organisation folder above other models.
        std::fs::write(tmp.path().join("mmproj-stray.gguf"), b"x").unwrap();
        let text_repo = tmp.path().join("bartowski").join("Llama-GGUF").join("Q4");
        std::fs::create_dir_all(&text_repo).unwrap();
        std::fs::write(tmp.path().join("bartowski").join("mmproj-org.gguf"), b"x").unwrap();
        std::fs::write(text_repo.join("Llama-Q4_K_M.gguf"), b"weights").unwrap();

        let mut models = scan_model_directories(&[tmp.path().to_path_buf()]);
        assert_eq!(models.len(), 2);
        let text = models
            .iter()
            .position(|m| m.id.contains("Llama"))
            .expect("text model");
        assert!(
            models.remove(text).mmproj_path.is_none(),
            "stray projectors stay unattached"
        );
        assert_eq!(
            models[0].mmproj_path.as_deref(),
            Some(repo.join("mmproj-F16.gguf").as_path())
        );
        assert_eq!(models[0].mmproj_bytes, 9);
        assert!(
            models[0]
                .draft_path
                .as_ref()
                .is_some_and(|p| p.ends_with("mtp-Qwen4-35B-A3B.gguf"))
        );
        assert_eq!(models[0].draft_bytes, 5);
    }

    #[test]
    fn scans_whisper_ggml_and_stable_diffusion_bundles() {
        let tmp = tempfile::tempdir().unwrap();
        // Valid Whisper GGML binary + unrelated non-GGML .bin (must be ignored).
        std::fs::write(
            tmp.path().join("ggml-large-v3-turbo.bin"),
            b"lmgg-whisper-data",
        )
        .unwrap();
        std::fs::write(tmp.path().join("random-blob.bin"), b"not-ggml").unwrap();

        // Modular FLUX folder with diffusion GGUF + VAE + CLIP-L + T5-XXL companions.
        let flux_dir = tmp.path().join("flux-schnell");
        std::fs::create_dir_all(&flux_dir).unwrap();
        std::fs::write(flux_dir.join("flux1-schnell-Q4_K_S.gguf"), b"diffusion").unwrap();
        std::fs::write(flux_dir.join("ae.safetensors"), b"vae-bytes").unwrap();
        std::fs::write(flux_dir.join("clip_l.safetensors"), b"clipl").unwrap();
        std::fs::write(flux_dir.join("t5xxl_fp8.safetensors"), b"t5-encoder").unwrap();

        // Single-file SDXL safetensors checkpoint.
        std::fs::write(tmp.path().join("sdxl-base-1.0.safetensors"), b"checkpoint").unwrap();

        let models = scan_model_directories(&[tmp.path().to_path_buf()]);
        assert_eq!(
            models.len(),
            3,
            "found: {:?}",
            models.iter().map(|m| &m.id).collect::<Vec<_>>()
        );

        let whisper = models
            .iter()
            .find(|m| m.id.contains("large-v3-turbo"))
            .unwrap();
        assert_eq!(whisper.engine, ModelEngine::WhisperCpp);

        let flux = models
            .iter()
            .find(|m| m.id.contains("flux1-schnell"))
            .unwrap();
        assert_eq!(flux.engine, ModelEngine::StableDiffusionCpp);
        let comp = flux.sd_components.as_ref().expect("paired SD components");
        assert!(
            comp.vae_path
                .as_ref()
                .is_some_and(|p| p.ends_with("ae.safetensors"))
        );
        assert!(
            comp.clip_l_path
                .as_ref()
                .is_some_and(|p| p.ends_with("clip_l.safetensors"))
        );
        assert!(
            comp.t5xxl_path
                .as_ref()
                .is_some_and(|p| p.ends_with("t5xxl_fp8.safetensors"))
        );
        assert_eq!(comp.total_bytes, 9 + 5 + 10);

        let sdxl = models.iter().find(|m| m.id.contains("sdxl-base")).unwrap();
        assert_eq!(sdxl.engine, ModelEngine::StableDiffusionCpp);
        assert!(sdxl.sd_components.is_none());
    }

    #[test]
    fn scans_english_tiny_voca_onnx_bundle_once_with_companion_size() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("n4ze3m").join("tiny-voca");
        std::fs::create_dir_all(repo.join("onnx")).unwrap();
        std::fs::create_dir_all(repo.join("phonemizer")).unwrap();
        let cfg = r#"{
            "sample_rate": 24000,
            "voices": ["F2", "M2"],
            "phonemizer": {"name": "dizione", "version": 4},
            "onnx": {"file": "onnx/model.onnx", "inputs": ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range"]},
            "vocab": {"<pad>": 0, "<bos>": 1, "<eos>": 2}
        }"#;
        std::fs::write(repo.join("config.json"), cfg).unwrap();
        std::fs::write(repo.join("onnx").join("model.onnx"), b"model-weights").unwrap();
        for name in [
            "lexicon.tsv",
            "align.json",
            "g2p.json",
            "g2p.npz",
            "homographs.json",
        ] {
            std::fs::write(repo.join("phonemizer").join(name), b"comp").unwrap();
        }

        let models = scan_model_directories(&[tmp.path().to_path_buf()]);
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m.id, "n4ze3m/tiny-voca/tiny-voca");
        assert_eq!(m.display_name, "tiny-voca");
        assert_eq!(m.source_repo.as_deref(), Some("n4ze3m/tiny-voca"));
        assert_eq!(m.engine, ModelEngine::Onnx);
        assert_eq!(m.architecture(), "tiny-voca");
        assert!(m.is_speech());
        assert_eq!(m.total_bytes, 13 + cfg.len() as u64 + 5 * 4);
        let onnx = m.onnx.as_ref().unwrap();
        assert_eq!(onnx.family, OnnxFamily::TinyVocaEnglish);
        assert_eq!(onnx.languages(), ["en"]);

        // Single-subfolder checkout (`<root>/tiny-voca/onnx/model.onnx`) must not treat `onnx` as the model name.
        let single_root = tempfile::tempdir().unwrap();
        let single_repo = single_root.path().join("tiny-voca");
        std::fs::create_dir_all(single_repo.join("onnx")).unwrap();
        std::fs::create_dir_all(single_repo.join("phonemizer")).unwrap();
        std::fs::write(single_repo.join("config.json"), cfg).unwrap();
        std::fs::write(
            single_repo.join("onnx").join("model.onnx"),
            b"model-weights",
        )
        .unwrap();
        for name in [
            "lexicon.tsv",
            "align.json",
            "g2p.json",
            "g2p.npz",
            "homographs.json",
        ] {
            std::fs::write(single_repo.join("phonemizer").join(name), b"comp").unwrap();
        }
        let single_models = scan_model_directories(&[single_root.path().to_path_buf()]);
        assert_eq!(single_models.len(), 1);
        assert_eq!(single_models[0].id, "tiny-voca");
        assert_eq!(single_models[0].display_name, "tiny-voca");
        assert_eq!(single_models[0].source_repo, None);
    }

    #[test]
    fn scans_kokoro_onnx_quant_variants_with_clean_ids_and_display_names() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp
            .path()
            .join("onnx-community")
            .join("Kokoro-82M-v1.0-ONNX");
        std::fs::create_dir_all(repo.join("onnx")).unwrap();
        std::fs::create_dir_all(repo.join("voices")).unwrap();
        std::fs::create_dir_all(repo.join("phonemizer")).unwrap();
        std::fs::write(
            repo.join("config.json"),
            r#"{"model_type":"style_text_to_speech_2"}"#,
        )
        .unwrap();
        std::fs::write(
            repo.join("tokenizer.json"),
            r#"{"model":{"vocab":{"$":0," ":16,"A":24,"I":25,"O":31,"ˈ":156,"ˌ":157}}}"#,
        )
        .unwrap();
        std::fs::write(repo.join("voices").join("af_heart.bin"), b"heart").unwrap();
        std::fs::write(repo.join("voices").join("am_michael.bin"), b"michael").unwrap();
        for name in [
            "lexicon.tsv",
            "align.json",
            "g2p.json",
            "g2p.npz",
            "homographs.json",
        ] {
            std::fs::write(repo.join("phonemizer").join(name), b"comp").unwrap();
        }
        std::fs::write(repo.join("onnx").join("model.onnx"), b"fp32-weights").unwrap();
        std::fs::write(repo.join("onnx").join("model_quantized.onnx"), b"int8").unwrap();
        std::fs::write(repo.join("onnx").join("model_q8f16.onnx"), b"q8f16").unwrap();

        let models = scan_model_directories(&[tmp.path().to_path_buf()]);
        assert_eq!(models.len(), 3);

        let fp32 = models
            .iter()
            .find(|m| m.id == "onnx-community/Kokoro-82M-v1.0-ONNX/Kokoro-82M-v1.0-ONNX")
            .expect("fp32 variant");
        assert_eq!(fp32.display_name, "Kokoro-82M-v1.0-ONNX");
        assert_eq!(fp32.quant.as_deref(), Some("FP32"));
        assert_eq!(fp32.architecture(), "kokoro");
        assert!(fp32.is_speech());
        assert!(!fp32.is_cpu_only());

        let int8 = models
            .iter()
            .find(|m| m.id == "onnx-community/Kokoro-82M-v1.0-ONNX/Kokoro-82M-v1.0-ONNX-INT8")
            .expect("int8 variant");
        assert_eq!(int8.display_name, "Kokoro-82M-v1.0-ONNX (INT8)");
        assert_eq!(int8.quant.as_deref(), Some("INT8"));
        assert_eq!(int8.architecture(), "kokoro");

        let q8 = models
            .iter()
            .find(|m| m.id == "onnx-community/Kokoro-82M-v1.0-ONNX/Kokoro-82M-v1.0-ONNX-Q8F16")
            .expect("q8f16 variant");
        assert_eq!(q8.display_name, "Kokoro-82M-v1.0-ONNX (Q8F16)");
        assert_eq!(q8.quant.as_deref(), Some("Q8F16"));
        assert_eq!(q8.onnx.as_ref().unwrap().voices, ["af_heart", "am_michael"]);
    }

    #[test]
    fn scans_mlx_directories_without_misclassifying_as_sd() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. Quantized 4-bit MLX folder (both quantization and quantization_config).
        let q4_dir = tmp.path().join("mlx-community").join("Qwen3-8B-4bit");
        std::fs::create_dir_all(&q4_dir).unwrap();
        let q4_cfg = r#"{
            "model_type": "qwen3",
            "max_position_embeddings": 32768,
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "hidden_size": 4096,
            "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
            "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"}
        }"#;
        std::fs::write(q4_dir.join("config.json"), q4_cfg).unwrap();
        std::fs::write(q4_dir.join("model.safetensors"), b"mlx-weights-1").unwrap();
        std::fs::write(q4_dir.join("model-00002-of-00002.safetensors"), b"w2").unwrap();
        std::fs::write(q4_dir.join("tokenizer.json"), b"{}").unwrap();

        // 2. Unquantized FP16 MLX folder with tokenizer.
        let fp16_dir = tmp.path().join("Llama-3-8B-Instruct");
        std::fs::create_dir_all(&fp16_dir).unwrap();
        std::fs::write(
            fp16_dir.join("config.json"),
            r#"{"model_type":"llama","torch_dtype":"float16","num_hidden_layers":32}"#,
        )
        .unwrap();
        std::fs::write(fp16_dir.join("model.safetensors"), b"fp16-weights").unwrap();
        std::fs::write(fp16_dir.join("tokenizer_config.json"), b"{}").unwrap();

        // 3. Diffusers SD component folder with _class_name must NOT be classified as MLX.
        let sd_dir = tmp.path().join("sd-unet");
        std::fs::create_dir_all(&sd_dir).unwrap();
        std::fs::write(
            sd_dir.join("config.json"),
            r#"{"model_type":"unet","_class_name":"UNet2DConditionModel"}"#,
        )
        .unwrap();
        std::fs::write(
            sd_dir.join("diffusion_pytorch_model.safetensors"),
            b"sd-unet-bytes",
        )
        .unwrap();
        std::fs::write(sd_dir.join("tokenizer.json"), b"{}").unwrap();

        // 4. Scratch directory `.enif-convert-*` must be ignored completely.
        let scratch_dir = tmp.path().join(".enif-convert-1234").join("mlx_out");
        std::fs::create_dir_all(&scratch_dir).unwrap();
        std::fs::write(
            scratch_dir.join("config.json"),
            r#"{"model_type":"llama","quantization":{"bits":4}}"#,
        )
        .unwrap();
        std::fs::write(scratch_dir.join("model.safetensors"), b"tmp").unwrap();
        let models = scan_model_directories(&[tmp.path().to_path_buf()]);
        assert_eq!(
            models.len(),
            3,
            "expected 2 MLX + 1 SD, got: {:?}",
            models.iter().map(|m| (&m.id, m.engine)).collect::<Vec<_>>()
        );

        let q4 = models
            .iter()
            .find(|m| m.display_name == "Qwen3-8B-4bit")
            .expect("q4 MLX model");
        assert_eq!(q4.engine, ModelEngine::Mlx);
        assert_eq!(q4.id, "mlx-community/Qwen3-8B-4bit");
        assert_eq!(q4.quant.as_deref(), Some("MLX-4bit"));
        assert_eq!(q4.shard_paths.len(), 2);
        assert_eq!(q4.architecture(), "qwen3");
        assert_eq!(q4.context_length(), Some(32768));
        assert_eq!(q4.block_count(), Some(36));
        assert_eq!(
            q4.source_repo.as_deref(),
            Some("mlx-community/Qwen3-8B-4bit")
        );
        assert_eq!(q4.task(&LoadPreset::default()), "chat");

        let fp16 = models
            .iter()
            .find(|m| m.display_name == "Llama-3-8B-Instruct")
            .expect("fp16 MLX model");
        assert_eq!(fp16.engine, ModelEngine::Mlx);
        assert_eq!(fp16.quant.as_deref(), Some("MLX-FP16"));
        assert_eq!(fp16.quant_display(), "MLX-FP16");

        let sd = models
            .iter()
            .find(|m| m.id.contains("diffusion_pytorch_model"))
            .expect("SD model kept as StableDiffusionCpp");
        assert_eq!(sd.engine, ModelEngine::StableDiffusionCpp);
    }

    #[test]
    fn scans_parakeet_tdt_bundle_with_clean_name_quant_and_hidden_companions() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp
            .path()
            .join("istupakov")
            .join("parakeet-tdt-0.6b-v3-onnx");
        std::fs::create_dir_all(&repo).unwrap();
        let cfg = r#"{
            "model_type": "nemo-conformer-tdt",
            "max_audio_samples": 6399999,
            "features_size": 128,
            "subsampling_factor": 8,
            "encoder_hidden_size": 1024,
            "decoder_layers": 2,
            "decoder_hidden_size": 640
        }"#;
        let vocab: String = (0..2100).map(|i| format!("tok{i} {i}\n")).collect();
        std::fs::write(repo.join("config.json"), cfg).unwrap();
        std::fs::write(repo.join("vocab.txt"), &vocab).unwrap();
        std::fs::write(repo.join("nemo128.onnx"), b"preproc").unwrap();
        std::fs::write(repo.join("encoder-model.int8.onnx"), b"enc-int8").unwrap();
        std::fs::write(repo.join("decoder_joint-model.int8.onnx"), b"dec-int8").unwrap();
        std::fs::write(repo.join("encoder-model.onnx"), b"enc-fp32").unwrap();
        std::fs::write(repo.join("encoder-model.onnx.data"), b"external-weights").unwrap();
        std::fs::write(repo.join("decoder_joint-model.onnx"), b"dec-fp32").unwrap();
        let models = scan_model_directories(&[tmp.path().to_path_buf()]);
        assert_eq!(
            models.len(),
            2,
            "companions (decoder_joint, nemo128) must never be listed: {:?}",
            models.iter().map(|m| &m.id).collect::<Vec<_>>()
        );

        let preset = LoadPreset::default();
        let int8 = models
            .iter()
            .find(|m| m.quant.as_deref() == Some("INT8"))
            .unwrap();
        assert_eq!(
            int8.id,
            "istupakov/parakeet-tdt-0.6b-v3-onnx/parakeet-tdt-0.6b-v3-onnx-INT8"
        );
        assert_eq!(int8.display_name, "parakeet-tdt-0.6b-v3-onnx");
        assert_eq!(int8.architecture(), "parakeet-tdt");
        assert_eq!(int8.engine, ModelEngine::Onnx);
        assert!(int8.is_transcription());
        assert!(!int8.is_speech());
        assert_eq!(int8.task(&preset), "audio");
        assert_eq!(
            int8.total_bytes,
            8 + 8 + 7 + vocab.len() as u64 + cfg.len() as u64
        );

        let fp32 = models
            .iter()
            .find(|m| m.quant.as_deref() == Some("FP32"))
            .unwrap();
        assert_eq!(
            fp32.id,
            "istupakov/parakeet-tdt-0.6b-v3-onnx/parakeet-tdt-0.6b-v3-onnx-FP32"
        );
        assert_eq!(fp32.display_name, "parakeet-tdt-0.6b-v3-onnx");
        assert_eq!(
            fp32.total_bytes,
            8 + 16 + 8 + 7 + vocab.len() as u64 + cfg.len() as u64
        );
    }
}
