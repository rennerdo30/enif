use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use enif_core::{
    LoadPreset, VramEstimate, estimate_vram_fit, infer_quant_from_filename,
    is_auxiliary_gguf_filename,
};
use futures_util::{StreamExt, stream};
use reqwest::header::{AUTHORIZATION, RANGE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::fs::OpenOptions;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::watch;
use uuid::Uuid;

const HF_API_BASE: &str = "https://huggingface.co";

#[derive(Debug, Error)]
pub enum HfError {
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Hugging Face API returned status {0}: {1}")]
    ApiStatus(u16, String),
    #[error("SHA256 mismatch for {file}: expected {expected}, got {actual}")]
    Sha256Mismatch {
        file: String,
        expected: String,
        actual: String,
    },
    #[error("Download cancelled")]
    Cancelled,
    #[error("Download paused")]
    Paused,
    #[error("Invalid file path in download: {0}")]
    InvalidPath(String),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HfSearchSort {
    Trending,
    #[default]
    Downloads,
    Likes,
    LastModified,
    CreatedAt,
    Size,
}

impl HfSearchSort {
    fn hub_sort(self) -> &'static str {
        match self {
            Self::Trending => "trendingScore",
            Self::Downloads | Self::Size => "downloads",
            Self::Likes => "likes",
            Self::LastModified => "lastModified",
            Self::CreatedAt => "createdAt",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HfSearchDirection {
    Asc,
    #[default]
    Desc,
}

impl HfSearchDirection {
    fn hub_direction(self) -> &'static str {
        match self {
            Self::Asc => "1",
            Self::Desc => "-1",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfRepoSummary {
    pub id: String,
    pub author: String,
    pub downloads: u64,
    pub likes: u64,
    #[serde(default)]
    pub trending_score: Option<f64>,
    pub last_modified: Option<String>,
    #[serde(default)]
    pub created_at: Option<String>,
    pub tags: Vec<String>,
    pub gated: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HfSearchFormat {
    #[default]
    Gguf,
    Safetensors,
    Mlx,
}

impl HfSearchFormat {
    fn hub_filter(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::Safetensors => "safetensors",
            Self::Mlx => "mlx",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfRepoSearchResult {
    #[serde(flatten)]
    pub repo: HfRepoSummary,
    #[serde(default)]
    pub files: Vec<HfGgufOptionSummary>,
    /// True when the repository tree could not be fetched; an empty list alone is ambiguous.
    #[serde(default)]
    pub files_error: bool,
    #[serde(default)]
    pub safetensors_total_bytes: Option<u64>,
    #[serde(default)]
    pub safetensors_count: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfFilePart {
    pub rfilename: String,
    pub size: u64,
    pub sha256: Option<String>,
    /// Optional upstream repo when a companion file (such as the Apache-2.0 `dizione` English
    /// phonemizer for Kokoro) is fetched from another Hugging Face repository.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_repo: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfSafetensorsRepoInfo {
    pub repo_id: String,
    #[serde(default = "default_main_revision")]
    pub revision: String,
    pub files: Vec<HfFilePart>,
    pub total_bytes: u64,
    pub safetensors_count: usize,
    pub has_config: bool,
    pub has_tokenizer: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfGgufOption {
    pub repo_id: String,
    pub display_name: String,
    pub quant: Option<String>,
    pub total_bytes: u64,
    pub parts: Vec<HfFilePart>,
    pub is_mmproj: bool,
    #[serde(default)]
    pub is_draft: bool,
    #[serde(default)]
    pub is_auxiliary: bool,
}

/// Lightweight file metadata included in discovery results. The full parts are fetched only
/// when a repository is opened or a download is started.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfGgufOptionSummary {
    pub repo_id: String,
    pub display_name: String,
    pub quant: Option<String>,
    pub total_bytes: u64,
    pub part_count: usize,
    pub is_mmproj: bool,
    #[serde(default)]
    pub is_draft: bool,
    #[serde(default)]
    pub is_auxiliary: bool,
}

impl From<HfGgufOption> for HfGgufOptionSummary {
    fn from(option: HfGgufOption) -> Self {
        Self {
            repo_id: option.repo_id,
            display_name: option.display_name,
            quant: option.quant,
            total_bytes: option.total_bytes,
            part_count: option.parts.len(),
            is_mmproj: option.is_mmproj,
            is_draft: option.is_draft,
            is_auxiliary: option.is_auxiliary,
        }
    }
}

impl HfGgufOption {
    pub fn estimate_fit(
        &self,
        preset: &LoadPreset,
        available_vram_bytes: u64,
        available_ram_bytes: u64,
    ) -> VramEstimate {
        if self.is_onnx() {
            let gpu_capable = self.parts.iter().any(|p| {
                let lower = p.rfilename.to_ascii_lowercase();
                lower.starts_with("voices/")
                    || lower.starts_with("encoder-model")
                    || lower.starts_with("decoder_joint-model")
            });
            if !gpu_capable || preset.gpu_layers == Some(0) {
                return VramEstimate {
                    weights_bytes: 0,
                    kv_cache_bytes: 0,
                    compute_overhead_bytes: 0,
                    total_required_bytes: 0,
                    available_vram_bytes,
                    available_ram_bytes,
                    fit: enif_core::VramFitLevel::FullGpu,
                    recommended_gpu_layers: None,
                    total_layers: None,
                    moe_plan: None,
                    distributed_nodes: 1,
                    local_vram_required_bytes: None,
                };
            }
            const ONNX_GPU_OVERHEAD_BYTES: u64 = 256 * 1024 * 1024;
            let weights_bytes = self.total_bytes;
            let compute_overhead_bytes = self.total_bytes.saturating_add(ONNX_GPU_OVERHEAD_BYTES);
            let total_required_bytes = weights_bytes.saturating_add(compute_overhead_bytes);
            let fit = if available_vram_bytes >= total_required_bytes {
                enif_core::VramFitLevel::FullGpu
            } else if available_ram_bytes >= total_required_bytes {
                enif_core::VramFitLevel::PartialOffload
            } else {
                enif_core::VramFitLevel::TooLarge
            };
            return VramEstimate {
                weights_bytes,
                kv_cache_bytes: 0,
                compute_overhead_bytes,
                total_required_bytes,
                available_vram_bytes,
                available_ram_bytes,
                fit,
                recommended_gpu_layers: None,
                total_layers: None,
                moe_plan: None,
                distributed_nodes: 1,
                local_vram_required_bytes: None,
            };
        }
        if self.is_mlx() {
            const MIB: u64 = 1024 * 1024;
            let weights_bytes = self.total_bytes;
            let ctx = u64::from(preset.context_length.max(512));
            let kv_bpe = match preset.mlx_kv_bits {
                Some(bits) if (1..=16).contains(&bits) => f64::from(bits) / 8.0 * 1.1,
                _ => 2.0,
            };
            let scale = ctx as f64 / 8192.0;
            let kv_cache_bytes =
                (((weights_bytes as f64) * 0.12 * scale * (kv_bpe / 2.0)) as u64).max(64 * MIB);
            let cache_headroom = preset
                .mlx_cache_limit_mib
                .map(|m| u64::from(m).saturating_mul(MIB))
                .unwrap_or(512 * MIB);
            let compute_overhead_bytes = (weights_bytes * 15 / 100).max(cache_headroom);
            let total_required_bytes = weights_bytes
                .saturating_add(kv_cache_bytes)
                .saturating_add(compute_overhead_bytes);
            let fit = if available_vram_bytes == 0 {
                enif_core::VramFitLevel::Unknown
            } else if total_required_bytes <= (available_vram_bytes as f64 * 0.95) as u64 {
                enif_core::VramFitLevel::FullGpu
            } else {
                enif_core::VramFitLevel::TooLarge
            };
            return VramEstimate {
                weights_bytes,
                kv_cache_bytes,
                compute_overhead_bytes,
                total_required_bytes,
                available_vram_bytes,
                available_ram_bytes,
                fit,
                recommended_gpu_layers: None,
                total_layers: None,
                moe_plan: None,
                distributed_nodes: 1,
                local_vram_required_bytes: None,
            };
        }
        estimate_vram_fit(
            self.total_bytes,
            None,
            preset,
            available_vram_bytes,
            available_ram_bytes,
        )
    }

    /// An ONNX speech or transcription model (with its companion files) for the managed ONNX Runtime engine.
    pub fn is_onnx(&self) -> bool {
        self.quant.as_deref() == Some(ONNX_LABEL)
            || self
                .parts
                .iter()
                .any(|p| p.rfilename.to_ascii_lowercase().ends_with(".onnx"))
    }

    /// An MLX model package (config.json, tokenizer, and safetensors weights) for Apple Silicon.
    pub fn is_mlx(&self) -> bool {
        self.quant
            .as_deref()
            .is_some_and(|q| q == MLX_LABEL || q.starts_with("MLX-"))
            || self
                .parts
                .iter()
                .any(|p| p.rfilename.to_ascii_lowercase().ends_with(".safetensors"))
    }

    /// Validates that `repo_id`, all `parts[*].rfilename`, and any `parts[*].source_repo`
    /// override are safe Hugging Face identifiers and paths (defense against URL/path injection).
    pub fn validate(&self) -> Result<(), HfError> {
        if !is_valid_hf_repo_id(&self.repo_id) {
            return Err(HfError::InvalidPath(format!(
                "invalid Hugging Face repository id: {}",
                self.repo_id
            )));
        }
        if self.parts.is_empty() {
            return Err(HfError::InvalidPath("download option has no files".into()));
        }
        for part in &self.parts {
            if !is_safe_relative_hf_path(&part.rfilename) {
                return Err(HfError::InvalidPath(part.rfilename.clone()));
            }
            if let Some(src) = &part.source_repo
                && (!is_valid_hf_repo_id(src)
                    || src != DIZIONE_PHONEMIZER_REPO
                    || !part
                        .rfilename
                        .to_ascii_lowercase()
                        .starts_with("phonemizer/"))
            {
                return Err(HfError::InvalidPath(format!(
                    "disallowed cross-repo source {src:?} for {}",
                    part.rfilename
                )));
            }
        }
        Ok(())
    }

    pub fn download_url(&self, part: &HfFilePart) -> String {
        let repo = part.source_repo.as_deref().unwrap_or(&self.repo_id);
        format!("{HF_API_BASE}/{repo}/resolve/main/{}", part.rfilename)
    }
}

const HF_TREE_CACHE_TTL: Duration = Duration::from_secs(300);
const HF_TREE_CACHE_MAX_ENTRIES: usize = 256;

type CachedTree = (Instant, Vec<HfGgufOption>);
type TreeCache = Arc<Mutex<HashMap<String, CachedTree>>>;
type CachedSafetensors = (Instant, HfSafetensorsRepoInfo);
type SafetensorsCache = Arc<Mutex<HashMap<String, CachedSafetensors>>>;

#[derive(Debug, Clone)]
pub struct HfClient {
    http: reqwest::Client,
    token: Option<String>,
    tree_cache: TreeCache,
    safetensors_cache: SafetensorsCache,
}

impl HfClient {
    pub fn new(token: Option<String>) -> Self {
        let http = reqwest::Client::builder()
            .user_agent("enif/0.1.0")
            .connect_timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            http,
            token: token.filter(|t| !t.trim().is_empty()),
            tree_cache: Arc::new(Mutex::new(HashMap::new())),
            safetensors_cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn with_token(&self, token: Option<String>) -> Self {
        let normalized = token.filter(|t| !t.trim().is_empty());
        if normalized == self.token {
            return self.clone();
        }
        Self {
            http: self.http.clone(),
            token: normalized,
            tree_cache: Arc::new(Mutex::new(HashMap::new())),
            safetensors_cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn apply_auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if let Some(tok) = &self.token {
            req.header(AUTHORIZATION, format!("Bearer {tok}"))
        } else {
            req
        }
    }

    /// Searches Hugging Face Hub for GGUF model repositories.
    /// If `query` is an exact `org/repo` path, queries that repository directly first.
    pub async fn search_gguf_models(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<HfRepoSummary>, HfError> {
        Ok(self
            .search_models_inner(
                query,
                HfSearchFormat::Gguf,
                HfSearchSort::Downloads,
                HfSearchDirection::Desc,
                limit,
                false,
            )
            .await?
            .into_iter()
            .map(|result| result.repo)
            .collect())
    }

    /// Searches Hub repositories and includes lightweight file summaries for sorting and fit
    /// estimates. A repository whose tree cannot be fetched remains in the results with an empty
    /// file list instead of failing the whole search.
    pub async fn search_gguf_models_detailed(
        &self,
        query: &str,
        limit: usize,
        sort: HfSearchSort,
        direction: HfSearchDirection,
    ) -> Result<Vec<HfRepoSearchResult>, HfError> {
        self.search_models_detailed(query, HfSearchFormat::Gguf, sort, direction, limit)
            .await
    }

    /// Searches Hub repositories filtered by `format` and enriches results with lightweight file
    /// or Safetensors metadata for sorting and fit estimates.
    pub async fn search_models_detailed(
        &self,
        query: &str,
        format: HfSearchFormat,
        sort: HfSearchSort,
        direction: HfSearchDirection,
        limit: usize,
    ) -> Result<Vec<HfRepoSearchResult>, HfError> {
        self.search_models_inner(query, format, sort, direction, limit, true)
            .await
    }

    async fn search_models_inner(
        &self,
        query: &str,
        format: HfSearchFormat,
        sort: HfSearchSort,
        direction: HfSearchDirection,
        limit: usize,
        include_files: bool,
    ) -> Result<Vec<HfRepoSearchResult>, HfError> {
        let trimmed = query.trim();
        let mut results = Vec::new();
        let mut direct_id = None;

        if trimmed.contains('/')
            && !trimmed.contains(' ')
            && let Ok(Some(direct)) = self.fetch_repo_info(trimmed).await
        {
            direct_id = Some(direct.id.clone());
            results.push(HfRepoSearchResult {
                repo: direct,
                files: Vec::new(),
                files_error: false,
                safetensors_total_bytes: None,
                safetensors_count: None,
            });
        }

        let url = format!("{HF_API_BASE}/api/models");
        let limit_str = limit.clamp(1, 50).to_string();
        // Size is ranked after reading the trees. Use the popular Hub page as the candidate pool;
        // the requested direction applies to the final size ordering instead.
        let hub_direction = if sort == HfSearchSort::Size {
            HfSearchDirection::Desc
        } else {
            direction
        };
        let mut params = vec![
            ("filter", format.hub_filter().to_string()),
            ("sort", sort.hub_sort().to_string()),
            ("direction", hub_direction.hub_direction().to_string()),
            ("limit", limit_str),
            // Ask for metadata explicitly instead of full=true, which also returns every sibling.
            ("expand[]", "author".to_string()),
            ("expand[]", "downloads".to_string()),
            ("expand[]", "gated".to_string()),
            ("expand[]", "likes".to_string()),
            ("expand[]", "trendingScore".to_string()),
            ("expand[]", "lastModified".to_string()),
            ("expand[]", "createdAt".to_string()),
            ("expand[]", "tags".to_string()),
        ];
        if !trimmed.is_empty() {
            params.push(("search", trimmed.to_string()));
        }

        let resp = self
            .apply_auth(self.http.get(&url).query(&params))
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(HfError::ApiStatus(status.as_u16(), body));
        }

        let raw: Vec<RawHfModel> = resp.json().await?;
        for item in raw {
            if results.iter().any(|r| r.repo.id == item.id) {
                continue;
            }
            results.push(HfRepoSearchResult {
                repo: item.into_summary(),
                files: Vec::new(),
                files_error: false,
                safetensors_total_bytes: None,
                safetensors_count: None,
            });
        }

        if include_files {
            let client = self.clone();
            results = stream::iter(results.into_iter().map(move |mut result| {
                let client = client.clone();
                async move {
                    match format {
                        HfSearchFormat::Gguf => {
                            let (files, files_error) = match tokio::time::timeout(
                                Duration::from_secs(20),
                                client.list_gguf_files(&result.repo.id),
                            )
                            .await
                            {
                                Ok(Ok(options)) => (
                                    options.into_iter().map(HfGgufOptionSummary::from).collect(),
                                    false,
                                ),
                                _ => (Vec::new(), true),
                            };
                            result.files = files;
                            result.files_error = files_error;
                        }
                        HfSearchFormat::Safetensors | HfSearchFormat::Mlx => {
                            match tokio::time::timeout(
                                Duration::from_secs(20),
                                client.inspect_safetensors_repo(&result.repo.id, None),
                            )
                            .await
                            {
                                Ok(Ok(info)) => {
                                    result.files = if format == HfSearchFormat::Mlx {
                                        build_mlx_option(
                                            &result.repo.id,
                                            info.files,
                                            &result.repo.tags,
                                            None,
                                        )
                                        .into_iter()
                                        .map(HfGgufOptionSummary::from)
                                        .collect()
                                    } else {
                                        Vec::new()
                                    };
                                    result.files_error = false;
                                    result.safetensors_total_bytes = Some(info.total_bytes);
                                    result.safetensors_count = Some(info.safetensors_count);
                                }
                                _ => {
                                    result.files = Vec::new();
                                    result.files_error = true;
                                    result.safetensors_total_bytes = None;
                                    result.safetensors_count = None;
                                }
                            }
                        }
                    }
                    result
                }
            }))
            .buffered(6)
            .collect()
            .await;
        }

        sort_search_results(&mut results, format, sort, direction);
        if let Some(exact_id) = direct_id
            && let Some(pos) = results.iter().position(|r| r.repo.id == exact_id)
        {
            let exact = results.remove(pos);
            results.insert(0, exact);
        }
        if include_files {
            results.truncate(limit.clamp(1, 50));
        }
        Ok(results)
    }

    pub async fn fetch_repo_info(&self, repo_id: &str) -> Result<Option<HfRepoSummary>, HfError> {
        let url = format!("{HF_API_BASE}/api/models/{repo_id}");
        let resp = self.apply_auth(self.http.get(&url)).send().await?;
        if resp.status().as_u16() == 404 {
            return Ok(None);
        }
        if !resp.status().is_success() {
            let code = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(HfError::ApiStatus(code, body));
        }
        let raw: RawHfModel = resp.json().await?;
        Ok(Some(raw.into_summary()))
    }

    async fn fetch_repo_config_json(
        &self,
        repo_id: &str,
    ) -> Result<Option<serde_json::Value>, HfError> {
        if !is_valid_hf_repo_id(repo_id) {
            return Ok(None);
        }
        let url = format!("{HF_API_BASE}/{repo_id}/resolve/main/config.json");
        let resp = tokio::time::timeout(
            Duration::from_secs(5),
            self.apply_auth(self.http.get(&url)).send(),
        )
        .await;
        let Ok(Ok(resp)) = resp else {
            return Ok(None);
        };
        if !resp.status().is_success() {
            return Ok(None);
        }
        const MAX_CONFIG_JSON_BYTES: usize = 2 * 1024 * 1024;
        let mut resp = resp;
        if resp
            .content_length()
            .is_some_and(|len| len > MAX_CONFIG_JSON_BYTES as u64)
        {
            return Ok(None);
        }
        let body = tokio::time::timeout(Duration::from_secs(5), async {
            let mut buf = Vec::new();
            while let Ok(Some(chunk)) = resp.chunk().await {
                if buf.len().saturating_add(chunk.len()) > MAX_CONFIG_JSON_BYTES {
                    return None;
                }
                buf.extend_from_slice(&chunk);
            }
            Some(buf)
        })
        .await;
        let Ok(Some(bytes)) = body else {
            return Ok(None);
        };
        match serde_json::from_slice(&bytes) {
            Ok(val) => Ok(Some(val)),
            Err(_) => Ok(None),
        }
    }

    /// Lists all GGUF quantizations (grouping multi-part shards) in a Hugging Face repo.
    pub async fn list_gguf_files(&self, repo_id: &str) -> Result<Vec<HfGgufOption>, HfError> {
        if let Ok(guard) = self.tree_cache.lock()
            && let Some((cached_at, cached)) = guard.get(repo_id)
            && cached_at.elapsed() < HF_TREE_CACHE_TTL
        {
            return Ok(cached.clone());
        }

        let url = format!("{HF_API_BASE}/api/models/{repo_id}/tree/main");
        let resp = self
            .apply_auth(self.http.get(&url).query(&[("recursive", "true")]))
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(HfError::ApiStatus(status.as_u16(), body));
        }

        let entries: Vec<RawTreeEntry> = resp.json().await?;
        let mut grouped: BTreeMap<String, Vec<HfFilePart>> = BTreeMap::new();
        let files: Vec<HfFilePart> = entries
            .iter()
            .filter(|e| e.entry_type == "file")
            .map(|e| HfFilePart {
                rfilename: e.path.clone(),
                size: e.lfs.as_ref().map_or(e.size, |l| l.size),
                sha256: e.lfs.as_ref().and_then(|l| l.oid.clone()),
                source_repo: None,
            })
            .collect();
        let (onnx_options, skip_gguf) = onnx_speech_options(repo_id, &files);

        if !skip_gguf {
            for f in &files {
                if !f.rfilename.to_ascii_lowercase().ends_with(".gguf") {
                    continue;
                }
                let key = group_key_for_hf_path(&f.rfilename);
                grouped.entry(key).or_default().push(f.clone());
            }
        }

        let mut options = Vec::with_capacity(grouped.len());
        for (display_name, mut parts) in grouped {
            parts.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));
            let total_bytes: u64 = parts.iter().map(|p| p.size).sum();
            let is_mmproj = display_name.to_ascii_lowercase().contains("mmproj")
                || parts
                    .iter()
                    .any(|part| part.rfilename.to_ascii_lowercase().contains("mmproj"));
            let is_draft = !is_mmproj
                && (is_draft_hf_path(&display_name)
                    || parts.iter().any(|part| is_draft_hf_path(&part.rfilename)));
            let is_auxiliary = is_mmproj
                || is_draft
                || is_auxiliary_hf_path(&display_name)
                || parts
                    .iter()
                    .any(|part| is_auxiliary_hf_path(&part.rfilename));
            let quant = infer_quant_from_filename(&display_name);
            options.push(HfGgufOption {
                repo_id: repo_id.to_string(),
                display_name,
                quant,
                total_bytes,
                parts,
                is_mmproj,
                is_draft,
                is_auxiliary,
            });
        }

        options.extend(onnx_options);

        // Fallback for pre-quantized MLX model repositories (no GGUF or ONNX speech files).
        if options.is_empty() {
            let selected = select_safetensors_repo_files(&entries);
            let has_config = selected
                .iter()
                .any(|p| p.rfilename.eq_ignore_ascii_case("config.json"));
            let has_weights = selected.iter().any(|p| {
                !p.rfilename.contains('/')
                    && p.rfilename.to_ascii_lowercase().ends_with(".safetensors")
            });
            let has_tokenizer = selected.iter().any(|p| is_mlx_tokenizer_file(&p.rfilename));
            if has_config && has_weights && has_tokenizer {
                let mut tags = Vec::new();
                if !has_mlx_repo_signal(repo_id, &tags, None)
                    && let Ok(Some(info)) = self.fetch_repo_info(repo_id).await
                {
                    tags = info.tags;
                }
                let config = self.fetch_repo_config_json(repo_id).await.ok().flatten();
                if let Some(mlx_opt) = build_mlx_option(repo_id, selected, &tags, config.as_ref()) {
                    options.push(mlx_opt);
                }
            }
        }
        // Put main standalone model weights first (sorted by size ascending); auxiliary files
        // (`mmproj`, `mtp-*`, `imatrix`, `vocab`) go at the bottom.
        options.sort_by(|a, b| {
            a.is_auxiliary
                .cmp(&b.is_auxiliary)
                .then_with(|| a.total_bytes.cmp(&b.total_bytes))
        });

        if let Ok(mut guard) = self.tree_cache.lock() {
            let now = Instant::now();
            if guard.len() >= HF_TREE_CACHE_MAX_ENTRIES {
                guard.retain(|_, (ts, _)| now.saturating_duration_since(*ts) < HF_TREE_CACHE_TTL);
            }
            if guard.len() >= HF_TREE_CACHE_MAX_ENTRIES
                && let Some(oldest_key) = guard
                    .iter()
                    .min_by_key(|(_, (ts, _))| *ts)
                    .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_key);
            }
            guard.insert(repo_id.to_string(), (now, options.clone()));
        }

        Ok(options)
    }

    /// Inspects a Hugging Face repository for root-level Safetensors weights and companion
    /// config/tokenizer files suitable for local conversion or hosting.
    pub async fn inspect_safetensors_repo(
        &self,
        repo_id: &str,
        revision: Option<&str>,
    ) -> Result<HfSafetensorsRepoInfo, HfError> {
        if !is_valid_hf_repo_id(repo_id) {
            return Err(HfError::ApiStatus(
                400,
                format!("Invalid repository id: {repo_id}"),
            ));
        }
        let rev = revision
            .map(str::trim)
            .filter(|r| !r.is_empty())
            .unwrap_or("main");
        if !is_valid_hf_revision(rev) {
            return Err(HfError::ApiStatus(400, format!("Invalid revision: {rev}")));
        }

        let cache_key = format!("{repo_id}@{rev}");
        if let Ok(guard) = self.safetensors_cache.lock()
            && let Some((cached_at, cached)) = guard.get(&cache_key)
            && cached_at.elapsed() < HF_TREE_CACHE_TTL
        {
            return Ok(cached.clone());
        }

        let encoded_rev = encode_hf_revision(rev);
        let url = format!("{HF_API_BASE}/api/models/{repo_id}/tree/{encoded_rev}");
        let resp = self
            .apply_auth(self.http.get(&url).query(&[("recursive", "true")]))
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(HfError::ApiStatus(status.as_u16(), body));
        }

        let entries: Vec<RawTreeEntry> = resp.json().await?;
        let files = select_safetensors_repo_files(&entries);
        let total_bytes: u64 = files.iter().map(|p| p.size).sum();
        let safetensors_count = files
            .iter()
            .filter(|p| p.rfilename.to_ascii_lowercase().ends_with(".safetensors"))
            .count();
        let has_config = files
            .iter()
            .any(|p| p.rfilename.eq_ignore_ascii_case("config.json"));
        let has_tokenizer = files.iter().any(|p| {
            let lower = p.rfilename.to_ascii_lowercase();
            matches!(
                lower.as_str(),
                "tokenizer.json" | "tokenizer.model" | "spiece.model" | "vocab.json" | "vocab.txt"
            ) || lower.ends_with(".tiktoken")
        });

        let info = HfSafetensorsRepoInfo {
            repo_id: repo_id.to_string(),
            revision: rev.to_string(),
            files,
            total_bytes,
            safetensors_count,
            has_config,
            has_tokenizer,
        };

        if let Ok(mut guard) = self.safetensors_cache.lock() {
            let now = Instant::now();
            if guard.len() >= HF_TREE_CACHE_MAX_ENTRIES {
                guard.retain(|_, (ts, _)| now.saturating_duration_since(*ts) < HF_TREE_CACHE_TTL);
            }
            if guard.len() >= HF_TREE_CACHE_MAX_ENTRIES
                && let Some(oldest_key) = guard
                    .iter()
                    .min_by_key(|(_, (ts, _))| *ts)
                    .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_key);
            }
            guard.insert(cache_key, (now, info.clone()));
        }

        Ok(info)
    }

    /// Downloads all selected files from a Safetensors repository into `dest_dir` with `.part`
    /// Range resume, SHA256 verification (when available), cancellation, and throttled progress.
    pub async fn download_safetensors_repo<F>(
        &self,
        info: &HfSafetensorsRepoInfo,
        dest_dir: &Path,
        cancelled: &AtomicBool,
        mut on_progress: F,
    ) -> Result<PathBuf, HfError>
    where
        F: FnMut(u64, u64, &str),
    {
        if !is_valid_hf_repo_id(&info.repo_id) {
            return Err(HfError::ApiStatus(
                400,
                format!("Invalid repository id: {}", info.repo_id),
            ));
        }
        let rev = match info.revision.trim() {
            "" => "main",
            r => r,
        };
        if !is_valid_hf_revision(rev) {
            return Err(HfError::ApiStatus(400, format!("Invalid revision: {rev}")));
        }
        let encoded_rev = encode_hf_revision(rev);

        tokio::fs::create_dir_all(dest_dir).await?;

        let mut base_done = 0u64;

        for part in &info.files {
            if cancelled.load(AtomicOrdering::SeqCst) {
                return Err(HfError::Cancelled);
            }
            if !is_safe_relative_hf_path(&part.rfilename) {
                return Err(HfError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("Unsafe relative Hugging Face path: {}", part.rfilename),
                )));
            }

            let file_name = part.rfilename.rsplit('/').next().unwrap_or(&part.rfilename);
            let final_path = dest_dir.join(&part.rfilename);
            if let Some(parent) = final_path.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            let part_path = part_temp_path(&final_path);

            if part.size > 0
                && final_path.exists()
                && tokio::fs::metadata(&final_path)
                    .await
                    .is_ok_and(|m| m.len() == part.size)
            {
                base_done = base_done.saturating_add(part.size);
                on_progress(base_done, info.total_bytes, &part.rfilename);
                continue;
            }

            let existing = tokio::fs::metadata(&part_path)
                .await
                .map(|m| m.len())
                .unwrap_or(0);

            let url = format!(
                "{HF_API_BASE}/{}/resolve/{encoded_rev}/{}",
                info.repo_id, part.rfilename
            );
            let (resp, resumed) =
                send_with_range_recovery(self, &url, &part_path, existing).await?;

            let mut file = if resumed {
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&part_path)
                    .await?
            } else {
                OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&part_path)
                    .await?
            };

            let mut part_done = if resumed { existing } else { 0 };
            on_progress(
                base_done.saturating_add(part_done),
                info.total_bytes,
                &part.rfilename,
            );

            let mut stream = resp.bytes_stream();
            let mut last_tick = Instant::now();

            while let Some(chunk) = stream.next().await {
                if cancelled.load(AtomicOrdering::SeqCst) {
                    drop(file);
                    let _ = tokio::fs::remove_file(&part_path).await;
                    return Err(HfError::Cancelled);
                }

                let chunk = chunk?;
                file.write_all(&chunk).await?;
                part_done = part_done.saturating_add(chunk.len() as u64);

                if last_tick.elapsed() >= Duration::from_millis(250) {
                    last_tick = Instant::now();
                    on_progress(
                        base_done.saturating_add(part_done),
                        info.total_bytes,
                        &part.rfilename,
                    );
                }
            }
            file.flush().await?;
            drop(file);

            if let Some(expected) = &part.sha256 {
                verify_sha256(&part_path, expected, file_name).await?;
            }
            tokio::fs::rename(&part_path, &final_path).await?;
            base_done = base_done.saturating_add(part.size.max(part_done));
            on_progress(base_done, info.total_bytes, &part.rfilename);
        }

        Ok(dest_dir.to_path_buf())
    }
}

const SAFETENSORS_COMPANION_FILES: [&str; 22] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tekken.json",
    "params.json",
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
    "image_processor_config.json",
    "video_processor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "adapter_config.json",
];

fn default_main_revision() -> String {
    "main".to_string()
}

fn encode_hf_revision(rev: &str) -> String {
    rev.replace('/', "%2F")
}

/// Validates a Hugging Face git revision (branch, tag, commit SHA, or `refs/pr/<n>`).
pub fn is_valid_hf_revision(rev: &str) -> bool {
    if rev.is_empty() || rev.len() > 128 {
        return false;
    }
    if rev.starts_with('/') || rev.ends_with('/') || rev.contains("..") || rev.contains("//") {
        return false;
    }
    rev.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/'))
        && rev
            .split('/')
            .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

fn is_valid_hf_repo_id(repo_id: &str) -> bool {
    if repo_id.is_empty() || repo_id.len() > 200 {
        return false;
    }
    let parts: Vec<&str> = repo_id.split('/').collect();
    if parts.is_empty() || parts.len() > 2 {
        return false;
    }
    parts.iter().all(|seg| {
        !seg.is_empty()
            && *seg != "."
            && *seg != ".."
            && !seg.contains("..")
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    })
}

fn is_safe_relative_hf_path(path: &str) -> bool {
    if path.is_empty()
        || path.starts_with('/')
        || path.starts_with('\\')
        || path.contains('\\')
        || path.contains(':')
        || path.contains('\0')
    {
        return false;
    }
    path.split('/')
        .all(|component| !component.is_empty() && component != "." && component != "..")
}

fn select_safetensors_repo_files(entries: &[RawTreeEntry]) -> Vec<HfFilePart> {
    let mut files: Vec<HfFilePart> = entries
        .iter()
        .filter(|e| {
            if e.entry_type != "file" || e.path.contains('/') || !is_safe_relative_hf_path(&e.path)
            {
                return false;
            }
            let lower = e.path.to_ascii_lowercase();
            lower.ends_with(".safetensors")
                || lower.ends_with(".safetensors.index.json")
                || lower.ends_with(".tiktoken")
                || SAFETENSORS_COMPANION_FILES.contains(&lower.as_str())
        })
        .map(|e| HfFilePart {
            rfilename: e.path.clone(),
            size: e.lfs.as_ref().map_or(e.size, |l| l.size),
            sha256: e.lfs.as_ref().and_then(|l| l.oid.clone()),
            source_repo: None,
        })
        .collect();
    files.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));
    files
}

/// Format label of ONNX download options.
const ONNX_LABEL: &str = "ONNX";
/// Base format label of MLX download options.
const MLX_LABEL: &str = "MLX";

fn is_mlx_tokenizer_file(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "tokenizer.json"
            | "tokenizer_config.json"
            | "tokenizer.model"
            | "spiece.model"
            | "sentencepiece.bpe.model"
            | "tekken.json"
            | "vocab.json"
            | "vocab.txt"
    ) || lower.ends_with(".tiktoken")
}

fn has_mlx_bit_suffix(repo_id: &str) -> bool {
    let lower = repo_id.to_ascii_lowercase();
    let repo_name = lower.rsplit('/').next().unwrap_or(&lower);
    repo_name
        .split(['-', '_', '.', ' '])
        .any(|tok| matches!(tok, "2bit" | "3bit" | "4bit" | "6bit" | "8bit"))
}

fn infer_mlx_quant(repo_id: &str, config: Option<&serde_json::Value>) -> String {
    if let Some(bits) = config
        .and_then(|v| {
            v.get("quantization")
                .or_else(|| v.get("quantization_config"))
        })
        .and_then(|q| q.get("bits"))
        .and_then(|b| b.as_u64())
        && matches!(bits, 2 | 3 | 4 | 6 | 8)
    {
        return format!("MLX-{bits}bit");
    }

    let lower = repo_id.to_ascii_lowercase();
    let repo_name = lower.rsplit('/').next().unwrap_or(&lower);
    for (needle, label) in [
        ("2bit", "MLX-2bit"),
        ("3bit", "MLX-3bit"),
        ("4bit", "MLX-4bit"),
        ("6bit", "MLX-6bit"),
        ("8bit", "MLX-8bit"),
        ("bf16", "MLX-BF16"),
        ("fp16", "MLX-FP16"),
    ] {
        if repo_name
            .split(['-', '_', '.', ' '])
            .any(|tok| tok == needle)
        {
            return label.to_string();
        }
    }

    if let Some(dtype) = config
        .and_then(|v| v.get("torch_dtype").or_else(|| v.get("dtype")))
        .and_then(|d| d.as_str())
        .map(|s| s.to_ascii_lowercase())
    {
        match dtype.as_str() {
            "bfloat16" | "bf16" => return "MLX-BF16".to_string(),
            "float16" | "fp16" | "half" => return "MLX-FP16".to_string(),
            _ => {}
        }
    }

    MLX_LABEL.to_string()
}

fn has_mlx_repo_signal(repo_id: &str, tags: &[String], config: Option<&serde_json::Value>) -> bool {
    let lower_id = repo_id.to_ascii_lowercase();
    if lower_id.starts_with("mlx-community/")
        || lower_id.contains("mlx")
        || has_mlx_bit_suffix(repo_id)
    {
        return true;
    }
    if tags.iter().any(|t| t.to_ascii_lowercase().contains("mlx")) {
        return true;
    }
    config.is_some_and(|v| {
        v.get("quantization")
            .or_else(|| v.get("quantization_config"))
            .is_some_and(|q| q.is_object())
    })
}

fn build_mlx_option(
    repo_id: &str,
    mut parts: Vec<HfFilePart>,
    tags: &[String],
    config: Option<&serde_json::Value>,
) -> Option<HfGgufOption> {
    let has_config = parts
        .iter()
        .any(|p| p.rfilename.eq_ignore_ascii_case("config.json"));
    let has_weights = parts.iter().any(|p| {
        !p.rfilename.contains('/') && p.rfilename.to_ascii_lowercase().ends_with(".safetensors")
    });
    let has_tokenizer = parts.iter().any(|p| is_mlx_tokenizer_file(&p.rfilename));
    if !has_config || !has_weights || !has_tokenizer {
        return None;
    }
    if !has_mlx_repo_signal(repo_id, tags, config) {
        return None;
    }
    // Reject diffusers components/pipelines when config.json is available.
    if let Some(obj) = config.and_then(|v| v.as_object()) {
        let has_quant = obj
            .get("quantization")
            .or_else(|| obj.get("quantization_config"))
            .is_some_and(|q| q.is_object());
        if let Some(class_name) = obj.get("_class_name").and_then(|v| v.as_str())
            && (matches!(
                class_name,
                "UNet2DConditionModel" | "FluxTransformer2DModel" | "SD3Transformer2DModel"
            ) || (!has_quant
                && (class_name.ends_with("Pipeline") || class_name.ends_with("Model"))))
        {
            return None;
        }
    }

    parts.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));
    let total_bytes: u64 = parts.iter().map(|p| p.size).sum();
    let display_name = repo_id.rsplit('/').next().unwrap_or(repo_id).to_string();
    let quant = infer_mlx_quant(repo_id, config);

    Some(HfGgufOption {
        repo_id: repo_id.to_string(),
        display_name,
        quant: Some(quant),
        total_bytes,
        parts,
        is_mmproj: false,
        is_draft: false,
        is_auxiliary: false,
    })
}
/// Name fragments of the companion models a German ONNX speech model needs next to it.
const ONNX_COMPANION_MARKERS: [&str; 2] = ["g2p", "vocos"];
/// The companion that is required (letter-to-sound); the vocoder is optional.
const ONNX_REQUIRED_COMPANION: &str = "g2p";
/// Required files inside `phonemizer/` for English `tiny-voca` (`dizione`).
const DIZIONE_REQUIRED: [&str; 5] = [
    "phonemizer/lexicon.tsv",
    "phonemizer/align.json",
    "phonemizer/g2p.json",
    "phonemizer/g2p.npz",
    "phonemizer/homographs.json",
];
/// Upstream repo providing the Apache-2.0 / BSD-licensed `dizione` English phonemizer data bundled
/// alongside Kokoro pulls so English TTS works out of the box without eSpeak.
const DIZIONE_PHONEMIZER_REPO: &str = "n4ze3m/tiny-voca";
const KOKORO_PHONEMIZER_FILES: [(&str, u64, Option<&str>); 7] = [
    ("phonemizer/LICENSE.cmudict", 1_754, None),
    ("phonemizer/LICENSE.homograph-data", 11_358, None),
    ("phonemizer/align.json", 29_729, None),
    ("phonemizer/g2p.json", 834, None),
    (
        "phonemizer/g2p.npz",
        1_840_104,
        Some("eb3fd519ff00e72d850928d2fccb968adc36134bca2f3bda09de7e794c2ed01b"),
    ),
    ("phonemizer/homographs.json", 51_956, None),
    ("phonemizer/lexicon.tsv", 3_454_357, None),
];

/// ONNX speech models of a repository (for Enif's built-in ONNX engine):
/// - German `tiny-voca` (`apptor/apptor-tiny-tts*`): each root `.onnx` with its `.json` description,
///   downloaded together with the root's letter-to-sound model and optional vocoder.
/// - English `tiny-voca` (`n4ze3m/tiny-voca`): `onnx/model.onnx` + `config.json` + `phonemizer/*`,
///   preserving relative paths and skipping `.pt`, `gguf/*`, `samples/*` and images.
/// - Kokoro-82M (`onnx-community/Kokoro-82M-v1.0-ONNX`): each `onnx/model*.onnx` quant variant with
///   `config.json`, `tokenizer.json`, `voices/*.bin`, and the Apache-2.0/BSD `dizione` `phonemizer/*`.
///
/// The second tuple element is `true` when the repo is an English `tiny-voca` ONNX bundle whose
/// `gguf/*` files are custom non-llama.cpp bundles and should not be offered alongside the ONNX option.
fn onnx_speech_options(repo_id: &str, files: &[HfFilePart]) -> (Vec<HfGgufOption>, bool) {
    if let Some(en) = english_tiny_voca_option(repo_id, files) {
        return (vec![en], true);
    }
    let kokoro = kokoro_onnx_options(repo_id, files);
    if !kokoro.is_empty() {
        return (kokoro, false);
    }
    let parakeet = parakeet_tdt_options(repo_id, files);
    if !parakeet.is_empty() {
        return (parakeet, false);
    }
    let root: Vec<&HfFilePart> = files
        .iter()
        .filter(|f| !f.rfilename.contains('/'))
        .collect();
    let lower = |f: &HfFilePart| f.rfilename.to_ascii_lowercase();
    let is_companion = |f: &HfFilePart| {
        let n = lower(f);
        (n.ends_with(".onnx") || n.ends_with(".json"))
            && ONNX_COMPANION_MARKERS.iter().any(|m| n.contains(m))
    };
    let companions: Vec<HfFilePart> = root
        .iter()
        .filter(|f| is_companion(f))
        .map(|f| (*f).clone())
        .collect();
    if !companions
        .iter()
        .any(|f| lower(f).contains(ONNX_REQUIRED_COMPANION) && lower(f).ends_with(".onnx"))
    {
        return (Vec::new(), false);
    }
    let mut options = Vec::new();
    for model in root
        .iter()
        .filter(|f| lower(f).ends_with(".onnx") && !is_companion(f))
    {
        let stem = &model.rfilename[..model.rfilename.len() - ".onnx".len()];
        let Some(json) = root
            .iter()
            .find(|f| f.rfilename.eq_ignore_ascii_case(&format!("{stem}.json")))
        else {
            continue;
        };
        let mut parts = vec![(*model).clone(), (*json).clone()];
        parts.extend(companions.iter().cloned());
        options.push(HfGgufOption {
            repo_id: repo_id.to_string(),
            display_name: model.rfilename.clone(),
            quant: Some(ONNX_LABEL.to_string()),
            total_bytes: parts.iter().map(|p| p.size).sum(),
            parts,
            is_mmproj: false,
            is_draft: false,
            is_auxiliary: false,
        });
    }
    (options, false)
}

fn english_tiny_voca_option(repo_id: &str, files: &[HfFilePart]) -> Option<HfGgufOption> {
    let find = |path: &str| {
        files
            .iter()
            .find(|f| f.rfilename.eq_ignore_ascii_case(path))
    };
    let config = find("config.json")?;
    let model = find("onnx/model.onnx").or_else(|| {
        files.iter().find(|f| {
            let lower = f.rfilename.to_ascii_lowercase();
            lower.starts_with("onnx/")
                && !lower["onnx/".len()..].contains('/')
                && lower.ends_with(".onnx")
        })
    })?;
    if !DIZIONE_REQUIRED.iter().all(|req| find(req).is_some()) {
        return None;
    }
    let mut phonemizer_parts: Vec<HfFilePart> = files
        .iter()
        .filter(|f| {
            let lower = f.rfilename.to_ascii_lowercase();
            lower.starts_with("phonemizer/") && !lower["phonemizer/".len()..].contains('/')
        })
        .cloned()
        .collect();
    phonemizer_parts.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));

    let mut parts = Vec::with_capacity(2 + phonemizer_parts.len());
    parts.push(model.clone());
    parts.push(config.clone());
    parts.extend(phonemizer_parts);
    Some(HfGgufOption {
        repo_id: repo_id.to_string(),
        display_name: model.rfilename.clone(),
        quant: Some(ONNX_LABEL.to_string()),
        total_bytes: parts.iter().map(|p| p.size).sum(),
        parts,
        is_mmproj: false,
        is_draft: false,
        is_auxiliary: false,
    })
}

fn kokoro_quant_label(rfilename: &str) -> &'static str {
    let fname = rfilename.rsplit('/').next().unwrap_or(rfilename);
    let stem = fname
        .strip_suffix(".onnx")
        .or_else(|| fname.strip_suffix(".ONNX"))
        .unwrap_or(fname)
        .to_ascii_lowercase();
    match stem.as_str() {
        "model_q8f16" => "Q8F16",
        "model_quantized" | "model_int8" => "INT8",
        "model_uint8f16" => "UINT8F16",
        "model_uint8" => "UINT8",
        "model_q4f16" => "Q4F16",
        "model_q4" => "Q4",
        "model_fp16" => "FP16",
        "model" => "FP32",
        _ if stem.contains("q8f16") => "Q8F16",
        _ if stem.contains("quantized") || stem.contains("int8") => "INT8",
        _ if stem.contains("uint8f16") => "UINT8F16",
        _ if stem.contains("uint8") => "UINT8",
        _ if stem.contains("q4f16") => "Q4F16",
        _ if stem.contains("q4") => "Q4",
        _ if stem.contains("fp16") => "FP16",
        _ => ONNX_LABEL,
    }
}

fn kokoro_onnx_options(repo_id: &str, files: &[HfFilePart]) -> Vec<HfGgufOption> {
    let find = |path: &str| {
        files
            .iter()
            .find(|f| f.rfilename.eq_ignore_ascii_case(path))
    };
    let Some(tokenizer) = find("tokenizer.json") else {
        return Vec::new();
    };
    let mut voice_parts: Vec<HfFilePart> = files
        .iter()
        .filter(|f| {
            let lower = f.rfilename.to_ascii_lowercase();
            lower.starts_with("voices/")
                && !lower["voices/".len()..].contains('/')
                && lower.ends_with(".bin")
        })
        .cloned()
        .collect();
    if voice_parts.is_empty() {
        return Vec::new();
    }
    voice_parts.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));

    let mut model_files: Vec<&HfFilePart> = files
        .iter()
        .filter(|f| {
            let lower = f.rfilename.to_ascii_lowercase();
            (lower.starts_with("onnx/")
                && !lower["onnx/".len()..].contains('/')
                && lower.ends_with(".onnx"))
                || (!lower.contains('/') && lower.contains("kokoro") && lower.ends_with(".onnx"))
        })
        .collect();
    if model_files.is_empty() {
        return Vec::new();
    }
    model_files.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));

    let config = find("config.json").cloned();
    let phonemizer_parts: Vec<HfFilePart> =
        if DIZIONE_REQUIRED.iter().all(|req| find(req).is_some()) {
            let mut local: Vec<HfFilePart> = files
                .iter()
                .filter(|f| {
                    let lower = f.rfilename.to_ascii_lowercase();
                    lower.starts_with("phonemizer/") && !lower["phonemizer/".len()..].contains('/')
                })
                .cloned()
                .collect();
            local.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));
            local
        } else {
            KOKORO_PHONEMIZER_FILES
                .iter()
                .map(|(path, size, sha)| HfFilePart {
                    rfilename: (*path).to_string(),
                    size: *size,
                    sha256: sha.map(str::to_string),
                    source_repo: Some(DIZIONE_PHONEMIZER_REPO.to_string()),
                })
                .collect()
        };

    let mut options = Vec::with_capacity(model_files.len());
    for model in model_files {
        let mut parts = Vec::with_capacity(2 + voice_parts.len() + phonemizer_parts.len() + 1);
        parts.push(model.clone());
        if let Some(cfg) = &config {
            parts.push(cfg.clone());
        }
        parts.push(tokenizer.clone());
        parts.extend(voice_parts.iter().cloned());
        parts.extend(phonemizer_parts.iter().cloned());
        options.push(HfGgufOption {
            repo_id: repo_id.to_string(),
            display_name: model.rfilename.clone(),
            quant: Some(kokoro_quant_label(&model.rfilename).to_string()),
            total_bytes: parts.iter().map(|p| p.size).sum(),
            parts,
            is_mmproj: false,
            is_draft: false,
            is_auxiliary: false,
        });
    }
    options
}

/// Parakeet-TDT ONNX bundles (`istupakov/parakeet-tdt-0.6b-v2-onnx`, `v3-onnx`):
/// pairs each root `encoder-model*.onnx` with its matching `decoder_joint-model*.onnx`, optional
/// external `.onnx.data` weights (for FP32), `nemo128.onnx` (or `nemo80.onnx`), `vocab.txt`,
/// and `config.json`.
fn parakeet_tdt_options(repo_id: &str, files: &[HfFilePart]) -> Vec<HfGgufOption> {
    let root: Vec<&HfFilePart> = files
        .iter()
        .filter(|f| !f.rfilename.contains('/'))
        .collect();
    let find = |name: &str| {
        root.iter()
            .copied()
            .find(|f| f.rfilename.eq_ignore_ascii_case(name))
    };
    let Some(config) = find("config.json") else {
        return Vec::new();
    };
    let Some(vocab) = find("vocab.txt") else {
        return Vec::new();
    };
    let Some(preproc) = find("nemo128.onnx").or_else(|| find("nemo80.onnx")) else {
        return Vec::new();
    };

    let repo_name = repo_id.rsplit('/').next().unwrap_or(repo_id);
    let mut options = Vec::new();
    for encoder in &root {
        let Some(suffix) = enif_core::onnx::parakeet_encoder_suffix(&encoder.rfilename) else {
            continue;
        };
        let decoder_name = format!("decoder_joint-model{suffix}.onnx");
        let Some(decoder) = find(&decoder_name) else {
            continue;
        };
        let quant = enif_core::onnx::parakeet_quant_label(Path::new(&encoder.rfilename))
            .unwrap_or_else(|| ONNX_LABEL.to_string());
        let mut parts = vec![(*encoder).clone()];
        if let Some(ext) = find(&format!("{}.data", encoder.rfilename)) {
            parts.push(ext.clone());
        }
        parts.push(decoder.clone());
        if let Some(ext) = find(&format!("{}.data", decoder.rfilename)) {
            parts.push(ext.clone());
        }
        parts.push(preproc.clone());
        parts.push(vocab.clone());
        parts.push(config.clone());
        options.push(HfGgufOption {
            repo_id: repo_id.to_string(),
            display_name: format!("{repo_name}-{quant}"),
            quant: Some(quant),
            total_bytes: parts.iter().map(|p| p.size).sum(),
            parts,
            is_mmproj: false,
            is_draft: false,
            is_auxiliary: false,
        });
    }
    options.sort_by_key(|o| o.total_bytes);
    options
}

fn sanitize_path_segment(segment: &str) -> Result<Option<String>, HfError> {
    if segment.is_empty() || segment == "." {
        return Ok(None);
    }
    if segment == ".." || segment.contains(':') {
        return Err(HfError::InvalidPath(segment.to_string()));
    }
    let safe: String = segment
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() || safe == "." || safe == ".." {
        return Err(HfError::InvalidPath(segment.to_string()));
    }
    Ok(Some(safe))
}

/// Destination path for a downloaded part under `dest_dir`.
/// ONNX speech bundles with subdirectories (`onnx/model.onnx`, `phonemizer/...`) keep their relative layout
/// so the local scanner finds their companions automatically; GGUF shards stay flat in `dest_dir`.
fn part_dest_path(
    dest_dir: &Path,
    option: &HfGgufOption,
    part: &HfFilePart,
) -> Result<PathBuf, HfError> {
    let mut segments = Vec::new();
    for raw in part.rfilename.split(['/', '\\']) {
        if let Some(safe) = sanitize_path_segment(raw)? {
            segments.push(safe);
        }
    }
    if segments.is_empty() {
        return Err(HfError::InvalidPath(part.rfilename.clone()));
    }
    if option.is_onnx() && segments.len() > 1 {
        let mut path = dest_dir.to_path_buf();
        for seg in segments {
            path.push(seg);
        }
        Ok(path)
    } else {
        Ok(dest_dir.join(segments.pop().unwrap()))
    }
}

fn part_temp_path(final_path: &Path) -> PathBuf {
    let file_name = final_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("download");
    final_path.with_file_name(format!("{file_name}.part"))
}

fn is_dflash_token(token: &str) -> bool {
    token == "dflash"
        || token
            .strip_prefix("dflash")
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

fn filename_tokens(file_name: &str) -> impl Iterator<Item = &str> {
    let stem = file_name.strip_suffix(".gguf").unwrap_or(file_name);
    stem.split(['-', '_', '.', ' ']).filter(|t| !t.is_empty())
}

/// Speculative-decoding / multi-token-prediction draft weights (MTP, DFlash) kept downloadable in
/// the file panel, while excluded from primary standalone model size/fit.
fn is_draft_hf_path(rfilename: &str) -> bool {
    let lower = rfilename.to_ascii_lowercase();
    let file_name = lower.rsplit('/').next().unwrap_or(&lower);
    lower.split('/').any(|part| part == "mtp")
        || filename_tokens(file_name).any(|tok| tok == "mtp" || is_dflash_token(tok))
}

/// Hub repositories often keep drafts and adapters in subdirectories. Classify using the full
/// path and token boundaries before grouping strips directories, so auxiliary artifacts never
/// become the repository's primary size/fit and real model names like `Flora` or `CodeRepair`
/// are not falsely flagged.
fn is_auxiliary_hf_path(rfilename: &str) -> bool {
    let lower = rfilename.to_ascii_lowercase();
    let file_name = lower.rsplit('/').next().unwrap_or(&lower);
    is_draft_hf_path(&lower)
        || file_name.contains("mmproj")
        || file_name.contains("imatrix")
        || file_name.contains("dense-only")
        || file_name.contains("dense_only")
        || file_name.starts_with("patch-")
        || file_name.contains("-patch-")
        || file_name.contains("_patch_")
        || lower.split('/').any(|part| part == "patch-all")
        || filename_tokens(file_name)
            .any(|tok| matches!(tok, "lora" | "adapter" | "adapters" | "denseonly"))
        || is_auxiliary_gguf_filename(file_name)
}

fn group_key_for_hf_path(rfilename: &str) -> String {
    let fname = rfilename.rsplit('/').next().unwrap_or(rfilename);
    let stem = fname
        .strip_suffix(".gguf")
        .or_else(|| fname.strip_suffix(".GGUF"))
        .unwrap_or(fname);
    if let Some(of_pos) = stem.rfind("-of-") {
        let total = &stem[of_pos + 4..];
        if total.len() == 5 && total.bytes().all(|b| b.is_ascii_digit()) {
            let prefix = &stem[..of_pos];
            if let Some(dash) = prefix.rfind('-') {
                let idx = &prefix[dash + 1..];
                if idx.len() == 5 && idx.bytes().all(|b| b.is_ascii_digit()) {
                    return format!("{}.gguf", &prefix[..dash]);
                }
            }
        }
    }
    fname.to_string()
}

fn repo_size_for(result: &HfRepoSearchResult, format: HfSearchFormat) -> Option<u64> {
    match format {
        HfSearchFormat::Gguf => result
            .files
            .iter()
            .filter(|file| !file.is_auxiliary)
            .map(|file| file.total_bytes)
            .min(),
        HfSearchFormat::Safetensors | HfSearchFormat::Mlx => {
            result.safetensors_total_bytes.filter(|&b| b > 0)
        }
    }
}

fn compare_values<T: Ord>(a: T, b: T, direction: HfSearchDirection) -> Ordering {
    match direction {
        HfSearchDirection::Asc => a.cmp(&b),
        HfSearchDirection::Desc => b.cmp(&a),
    }
}

fn compare_optional<T: Ord>(a: Option<T>, b: Option<T>, direction: HfSearchDirection) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => compare_values(a, b, direction),
        // Missing metadata is always placed after known values.
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn compare_optional_f64(a: Option<f64>, b: Option<f64>, direction: HfSearchDirection) -> Ordering {
    match (a.filter(|v| v.is_finite()), b.filter(|v| v.is_finite())) {
        (Some(a), Some(b)) => match direction {
            HfSearchDirection::Asc => a.total_cmp(&b),
            HfSearchDirection::Desc => b.total_cmp(&a),
        },
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn compare_timestamps(a: Option<&str>, b: Option<&str>, direction: HfSearchDirection) -> Ordering {
    let parsed_a = a.and_then(|s| DateTime::parse_from_rfc3339(s).ok());
    let parsed_b = b.and_then(|s| DateTime::parse_from_rfc3339(s).ok());
    match (parsed_a, parsed_b) {
        (Some(a), Some(b)) => compare_values(a, b, direction),
        _ => compare_optional(a, b, direction),
    }
}

fn sort_search_results(
    results: &mut [HfRepoSearchResult],
    format: HfSearchFormat,
    sort: HfSearchSort,
    direction: HfSearchDirection,
) {
    results.sort_by(|a, b| {
        let ordering = match sort {
            HfSearchSort::Trending => {
                compare_optional_f64(a.repo.trending_score, b.repo.trending_score, direction)
            }
            HfSearchSort::Downloads => {
                compare_values(a.repo.downloads, b.repo.downloads, direction)
            }
            HfSearchSort::Likes => compare_values(a.repo.likes, b.repo.likes, direction),
            HfSearchSort::LastModified => compare_timestamps(
                a.repo.last_modified.as_deref(),
                b.repo.last_modified.as_deref(),
                direction,
            ),
            HfSearchSort::CreatedAt => compare_timestamps(
                a.repo.created_at.as_deref(),
                b.repo.created_at.as_deref(),
                direction,
            ),
            HfSearchSort::Size => compare_optional(
                repo_size_for(a, format),
                repo_size_for(b, format),
                direction,
            ),
        };
        ordering.then_with(|| a.repo.id.cmp(&b.repo.id))
    });
}

#[derive(Debug, Deserialize)]
struct RawHfModel {
    id: String,
    #[serde(default)]
    author: Option<String>,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(rename = "trendingScore", default)]
    trending_score: Option<f64>,
    #[serde(rename = "lastModified", default)]
    last_modified: Option<String>,
    #[serde(rename = "createdAt", default)]
    created_at: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    gated: serde_json::Value,
}

impl RawHfModel {
    fn into_summary(self) -> HfRepoSummary {
        let author = self
            .author
            .unwrap_or_else(|| self.id.split('/').next().unwrap_or("unknown").to_string());
        let gated = match self.gated {
            serde_json::Value::Bool(b) => b,
            serde_json::Value::String(s) => !s.is_empty() && s != "false",
            _ => false,
        };
        HfRepoSummary {
            id: self.id,
            author,
            downloads: self.downloads,
            likes: self.likes,
            trending_score: self.trending_score,
            last_modified: self.last_modified,
            created_at: self.created_at,
            tags: self.tags,
            gated,
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<RawLfsInfo>,
}

#[derive(Debug, Deserialize)]
struct RawLfsInfo {
    oid: Option<String>,
    size: u64,
}

// ---------------------------------------------------------------------------
// Resumable Multi-Part Download Manager
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadStatus {
    Queued,
    Downloading,
    Paused,
    Verifying,
    Completed,
    Cancelled,
    Failed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadTaskInfo {
    pub id: Uuid,
    pub repo_id: String,
    pub display_name: String,
    pub quant: Option<String>,
    pub dest_dir: PathBuf,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bytes_per_sec: u64,
    pub status: DownloadStatus,
    pub started_at: DateTime<Utc>,
    pub completed_files: Vec<PathBuf>,
}

impl DownloadTaskInfo {
    pub fn progress(&self) -> f32 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.downloaded_bytes as f64 / self.total_bytes as f64).clamp(0.0, 1.0) as f32
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ControlSignal {
    Run,
    Pause,
    Cancel,
}

struct ManagedTask {
    info: DownloadTaskInfo,
    option: HfGgufOption,
    models_dir: PathBuf,
    ctrl_tx: watch::Sender<ControlSignal>,
}

#[derive(Clone)]
pub struct DownloadManager {
    client: Arc<Mutex<HfClient>>,
    tasks: Arc<Mutex<HashMap<Uuid, ManagedTask>>>,
}

impl DownloadManager {
    pub fn new(client: HfClient) -> Self {
        Self {
            client: Arc::new(Mutex::new(client)),
            tasks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn set_token(&self, token: Option<String>) {
        if let Ok(mut guard) = self.client.lock() {
            *guard = HfClient::new(token);
        }
    }

    pub fn snapshot(&self) -> Vec<DownloadTaskInfo> {
        let mut list: Vec<DownloadTaskInfo> = self
            .tasks
            .lock()
            .map(|m| m.values().map(|t| t.info.clone()).collect())
            .unwrap_or_default();
        list.sort_by_key(|a| std::cmp::Reverse(a.started_at));
        list
    }

    pub fn start_download(&self, option: HfGgufOption, models_dir: PathBuf) -> Uuid {
        let id = Uuid::new_v4();
        let dest_dir = repo_dest_dir(&models_dir, &option.repo_id);
        let (ctrl_tx, ctrl_rx) = watch::channel(ControlSignal::Run);

        let info = DownloadTaskInfo {
            id,
            repo_id: option.repo_id.clone(),
            display_name: option.display_name.clone(),
            quant: option.quant.clone(),
            dest_dir: dest_dir.clone(),
            downloaded_bytes: 0,
            total_bytes: option.total_bytes,
            speed_bytes_per_sec: 0,
            status: DownloadStatus::Queued,
            started_at: Utc::now(),
            completed_files: Vec::new(),
        };

        if let Ok(mut guard) = self.tasks.lock() {
            guard.insert(
                id,
                ManagedTask {
                    info,
                    option: option.clone(),
                    models_dir: models_dir.clone(),
                    ctrl_tx,
                },
            );
        }

        self.spawn_worker(id, option, dest_dir, ctrl_rx);
        id
    }

    pub fn pause(&self, id: Uuid) {
        if let Ok(mut guard) = self.tasks.lock()
            && let Some(task) = guard.get_mut(&id)
        {
            let _ = task.ctrl_tx.send(ControlSignal::Pause);
            task.info.status = DownloadStatus::Paused;
            task.info.speed_bytes_per_sec = 0;
        }
    }

    pub fn resume(&self, id: Uuid) {
        let maybe = {
            let Ok(mut guard) = self.tasks.lock() else {
                return;
            };
            let Some(task) = guard.get_mut(&id) else {
                return;
            };
            if !matches!(
                task.info.status,
                DownloadStatus::Paused | DownloadStatus::Failed(_)
            ) {
                return;
            }
            let (ctrl_tx, ctrl_rx) = watch::channel(ControlSignal::Run);
            task.ctrl_tx = ctrl_tx;
            task.info.status = DownloadStatus::Downloading;
            let dest_dir = repo_dest_dir(&task.models_dir, &task.option.repo_id);
            Some((task.option.clone(), dest_dir, ctrl_rx))
        };

        if let Some((option, dest_dir, ctrl_rx)) = maybe {
            self.spawn_worker(id, option, dest_dir, ctrl_rx);
        }
    }

    pub fn cancel(&self, id: Uuid) {
        if let Ok(mut guard) = self.tasks.lock()
            && let Some(task) = guard.get_mut(&id)
        {
            let _ = task.ctrl_tx.send(ControlSignal::Cancel);
            task.info.status = DownloadStatus::Cancelled;
            task.info.speed_bytes_per_sec = 0;
        }
    }

    pub fn clear_finished(&self) {
        if let Ok(mut guard) = self.tasks.lock() {
            guard.retain(|_, t| {
                !matches!(
                    t.info.status,
                    DownloadStatus::Completed
                        | DownloadStatus::Cancelled
                        | DownloadStatus::Failed(_)
                )
            });
        }
    }

    fn spawn_worker(
        &self,
        id: Uuid,
        option: HfGgufOption,
        dest_dir: PathBuf,
        ctrl_rx: watch::Receiver<ControlSignal>,
    ) {
        let tasks = Arc::clone(&self.tasks);
        let client = self
            .client
            .lock()
            .map(|c| c.clone())
            .unwrap_or_else(|_| HfClient::new(None));
        let models_dir = self
            .tasks
            .lock()
            .ok()
            .and_then(|g| g.get(&id).map(|t| t.models_dir.clone()))
            .unwrap_or_else(|| dest_dir.parent().unwrap_or(&dest_dir).to_path_buf());

        tokio::spawn(async move {
            let res = run_download_job(
                &client,
                id,
                &option,
                &models_dir,
                &dest_dir,
                &tasks,
                ctrl_rx,
            )
            .await;
            if let Ok(mut guard) = tasks.lock()
                && let Some(task) = guard.get_mut(&id)
            {
                task.info.speed_bytes_per_sec = 0;
                match res {
                    Ok(files) => {
                        task.info.completed_files = files;
                        task.info.downloaded_bytes = task.info.total_bytes;
                        task.info.status = DownloadStatus::Completed;
                    }
                    Err(HfError::Paused) => {
                        task.info.status = DownloadStatus::Paused;
                    }
                    Err(HfError::Cancelled) => {
                        task.info.status = DownloadStatus::Cancelled;
                    }
                    Err(err) => {
                        task.info.status = DownloadStatus::Failed(err.to_string());
                    }
                }
            }
        });
    }
}

/// RAII guard for a `.enif-incoming-<uuid>` staging directory. Removes the directory on drop
/// unless [`Self::commit`] has been called after promoting all completed files.
struct TempStageDir {
    path: PathBuf,
    committed: bool,
}

impl TempStageDir {
    async fn create(models_dir: &Path) -> Result<Self, HfError> {
        tokio::fs::create_dir_all(models_dir).await?;
        let path = models_dir.join(format!(".enif-incoming-{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&path).await?;
        Ok(Self {
            path,
            committed: false,
        })
    }

    async fn promote_to(
        mut self,
        dest_dir: &Path,
        files: &[(PathBuf, PathBuf)],
    ) -> Result<(), HfError> {
        if !dest_dir.exists() {
            if let Some(parent) = dest_dir.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            if tokio::fs::rename(&self.path, dest_dir).await.is_ok() {
                self.committed = true;
                return Ok(());
            }
        }
        tokio::fs::create_dir_all(dest_dir).await?;
        for (staged, final_path) in files {
            if let Some(parent) = final_path.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            tokio::fs::rename(staged, final_path).await?;
        }
        self.committed = true;
        let _ = tokio::fs::remove_dir_all(&self.path).await;
        Ok(())
    }
}

impl Drop for TempStageDir {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

/// Sends an HTTP GET with optional Range resume. If the server replies `416 Range Not Satisfiable`
/// for a stale `.part` file, deletes the `.part` file and retries once without a `Range` header.
async fn send_with_range_recovery(
    client: &HfClient,
    url: &str,
    part_path: &Path,
    existing: u64,
) -> Result<(reqwest::Response, bool), HfError> {
    let mut req = client.apply_auth(client.http.get(url));
    if existing > 0 {
        req = req.header(RANGE, format!("bytes={existing}-"));
    }
    let resp = req.send().await?;
    if resp.status().as_u16() == 416 && existing > 0 {
        tracing::warn!(
            "HTTP 416 Range Not Satisfiable for {} (stale .part of {existing} bytes); deleting and retrying without Range",
            part_path.display()
        );
        let _ = tokio::fs::remove_file(part_path).await;
        let retry_resp = client.apply_auth(client.http.get(url)).send().await?;
        let status = retry_resp.status();
        if !status.is_success() && status.as_u16() != 206 {
            let body = retry_resp.text().await.unwrap_or_default();
            return Err(HfError::ApiStatus(status.as_u16(), body));
        }
        return Ok((retry_resp, false));
    }
    let status = resp.status();
    if !status.is_success() && status.as_u16() != 206 {
        let body = resp.text().await.unwrap_or_default();
        return Err(HfError::ApiStatus(status.as_u16(), body));
    }
    let resumed = status.as_u16() == 206 && existing > 0;
    Ok((resp, resumed))
}

/// Standalone helper for CLI `enif pull` to download a GGUF option synchronously with a progress callback.
pub async fn download_option_blocking<F>(
    client: &HfClient,
    option: &HfGgufOption,
    models_dir: &Path,
    mut on_progress: F,
) -> Result<Vec<PathBuf>, HfError>
where
    F: FnMut(u64, u64, u64),
{
    option.validate()?;
    let dest_dir = repo_dest_dir(models_dir, &option.repo_id);
    let stage = if option.is_mlx() && option.parts.len() > 1 {
        Some(TempStageDir::create(models_dir).await?)
    } else {
        tokio::fs::create_dir_all(&dest_dir).await?;
        None
    };
    let work_dir = stage
        .as_ref()
        .map_or(dest_dir.as_path(), |s| s.path.as_path());

    let mut completed = Vec::with_capacity(option.parts.len());
    let mut staged_moves = Vec::with_capacity(option.parts.len());
    let mut base_done = 0u64;

    for part in &option.parts {
        let final_path = part_dest_path(&dest_dir, option, part)?;
        let target_path = part_dest_path(work_dir, option, part)?;
        let file_name = final_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&part.rfilename);
        if let Some(parent) = target_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let part_path = part_temp_path(&target_path);

        if final_path.exists()
            && tokio::fs::metadata(&final_path)
                .await
                .is_ok_and(|m| m.len() == part.size)
        {
            base_done = base_done.saturating_add(part.size);
            on_progress(base_done, option.total_bytes, 0);
            completed.push(final_path);
            continue;
        }

        let existing = tokio::fs::metadata(&part_path)
            .await
            .map(|m| m.len())
            .unwrap_or(0);

        let url = option.download_url(part);
        let (resp, resumed) = send_with_range_recovery(client, &url, &part_path, existing).await?;

        let mut file = if resumed {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part_path)
                .await?
        } else {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&part_path)
                .await?
        };

        let mut part_done = if resumed { existing } else { 0 };
        let mut stream = resp.bytes_stream();
        let mut last_tick = Instant::now();
        let mut bytes_since_tick = 0u64;
        let mut speed = 0u64;

        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            file.write_all(&chunk).await?;
            let n = chunk.len() as u64;
            part_done = part_done.saturating_add(n);
            bytes_since_tick = bytes_since_tick.saturating_add(n);
            let elapsed = last_tick.elapsed();
            if elapsed >= Duration::from_millis(250) {
                speed = ((bytes_since_tick as f64) / elapsed.as_secs_f64()) as u64;
                last_tick = Instant::now();
                bytes_since_tick = 0;
                on_progress(
                    base_done.saturating_add(part_done),
                    option.total_bytes,
                    speed,
                );
            }
        }
        file.flush().await?;
        drop(file);

        if let Some(expected) = &part.sha256 {
            verify_sha256(&part_path, expected, file_name).await?;
        }
        tokio::fs::rename(&part_path, &target_path).await?;
        if stage.is_some() {
            staged_moves.push((target_path, final_path.clone()));
        }
        base_done = base_done.saturating_add(part.size.max(part_done));
        on_progress(base_done, option.total_bytes, speed);
        completed.push(final_path);
    }

    if let Some(stage_dir) = stage {
        stage_dir.promote_to(&dest_dir, &staged_moves).await?;
    }

    Ok(completed)
}

async fn run_download_job(
    client: &HfClient,
    id: Uuid,
    option: &HfGgufOption,
    models_dir: &Path,
    dest_dir: &Path,
    tasks: &Arc<Mutex<HashMap<Uuid, ManagedTask>>>,
    ctrl_rx: watch::Receiver<ControlSignal>,
) -> Result<Vec<PathBuf>, HfError> {
    option.validate()?;
    let stage = if option.is_mlx() && option.parts.len() > 1 {
        Some(TempStageDir::create(models_dir).await?)
    } else {
        tokio::fs::create_dir_all(dest_dir).await?;
        None
    };
    let work_dir = stage.as_ref().map_or(dest_dir, |s| s.path.as_path());
    set_task_status(tasks, id, DownloadStatus::Downloading);

    let mut completed = Vec::with_capacity(option.parts.len());
    let mut staged_moves = Vec::with_capacity(option.parts.len());
    let mut base_done = 0u64;

    for part in &option.parts {
        check_ctrl(&ctrl_rx)?;

        let final_path = part_dest_path(dest_dir, option, part)?;
        let target_path = part_dest_path(work_dir, option, part)?;
        let file_name = final_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&part.rfilename);
        if let Some(parent) = target_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let part_path = part_temp_path(&target_path);

        if final_path.exists()
            && tokio::fs::metadata(&final_path)
                .await
                .is_ok_and(|m| m.len() == part.size)
        {
            base_done = base_done.saturating_add(part.size);
            update_task_progress(tasks, id, base_done, 0);
            completed.push(final_path);
            continue;
        }

        let existing = tokio::fs::metadata(&part_path)
            .await
            .map(|m| m.len())
            .unwrap_or(0);

        let url = option.download_url(part);
        let (resp, resumed) = send_with_range_recovery(client, &url, &part_path, existing).await?;

        let mut file = if resumed {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part_path)
                .await?
        } else {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&part_path)
                .await?
        };

        let mut part_done = if resumed { existing } else { 0 };
        update_task_progress(tasks, id, base_done.saturating_add(part_done), 0);

        let mut stream = resp.bytes_stream();
        let mut last_tick = Instant::now();
        let mut bytes_since_tick = 0u64;

        while let Some(chunk) = stream.next().await {
            if let Err(err) = check_ctrl(&ctrl_rx) {
                file.flush().await.ok();
                if matches!(err, HfError::Cancelled) {
                    drop(file);
                    let _ = tokio::fs::remove_file(&part_path).await;
                }
                return Err(err);
            }

            let chunk = chunk?;
            file.write_all(&chunk).await?;
            let n = chunk.len() as u64;
            part_done = part_done.saturating_add(n);
            bytes_since_tick = bytes_since_tick.saturating_add(n);

            let elapsed = last_tick.elapsed();
            if elapsed >= Duration::from_millis(250) {
                let speed = ((bytes_since_tick as f64) / elapsed.as_secs_f64()) as u64;
                last_tick = Instant::now();
                bytes_since_tick = 0;
                update_task_progress(tasks, id, base_done.saturating_add(part_done), speed);
            }
        }
        file.flush().await?;
        drop(file);

        if let Some(expected) = &part.sha256 {
            set_task_status(tasks, id, DownloadStatus::Verifying);
            verify_sha256(&part_path, expected, file_name).await?;
            set_task_status(tasks, id, DownloadStatus::Downloading);
        }

        tokio::fs::rename(&part_path, &target_path).await?;
        if stage.is_some() {
            staged_moves.push((target_path, final_path.clone()));
        }
        base_done = base_done.saturating_add(part.size.max(part_done));
        update_task_progress(tasks, id, base_done, 0);
        completed.push(final_path);
    }

    if let Some(stage_dir) = stage {
        stage_dir.promote_to(dest_dir, &staged_moves).await?;
    }

    Ok(completed)
}

fn check_ctrl(ctrl_rx: &watch::Receiver<ControlSignal>) -> Result<(), HfError> {
    match *ctrl_rx.borrow() {
        ControlSignal::Run => Ok(()),
        ControlSignal::Pause => Err(HfError::Paused),
        ControlSignal::Cancel => Err(HfError::Cancelled),
    }
}

fn set_task_status(
    tasks: &Arc<Mutex<HashMap<Uuid, ManagedTask>>>,
    id: Uuid,
    status: DownloadStatus,
) {
    if let Ok(mut guard) = tasks.lock()
        && let Some(task) = guard.get_mut(&id)
    {
        task.info.status = status;
    }
}

fn update_task_progress(
    tasks: &Arc<Mutex<HashMap<Uuid, ManagedTask>>>,
    id: Uuid,
    downloaded_bytes: u64,
    speed: u64,
) {
    if let Ok(mut guard) = tasks.lock()
        && let Some(task) = guard.get_mut(&id)
    {
        task.info.downloaded_bytes = downloaded_bytes;
        task.info.speed_bytes_per_sec = speed;
    }
}

async fn verify_sha256(path: &Path, expected: &str, file_name: &str) -> Result<(), HfError> {
    let mut file = tokio::fs::File::open(path).await?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut actual = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut actual, "{b:02x}");
    }
    if !actual.eq_ignore_ascii_case(expected.trim()) {
        // The bytes are wrong, so resuming would only append to a corrupt file: start over.
        drop(file);
        if let Err(err) = tokio::fs::remove_file(path).await {
            tracing::warn!("Cannot delete corrupt download {}: {err}", path.display());
        }
        return Err(HfError::Sha256Mismatch {
            file: file_name.to_string(),
            expected: expected.to_string(),
            actual,
        });
    }
    Ok(())
}

pub fn repo_dest_dir(models_dir: &Path, repo_id: &str) -> PathBuf {
    let mut dir = models_dir.to_path_buf();
    for segment in repo_id.split(['/', '\\']) {
        if segment.is_empty() || segment == "." || segment == ".." || segment.contains(':') {
            continue;
        }
        let safe: String = segment
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        if !safe.is_empty() && safe != "." && safe != ".." {
            dir.push(safe);
        }
    }
    dir
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str, size: u64) -> HfFilePart {
        HfFilePart {
            rfilename: name.into(),
            size,
            sha256: None,
            source_repo: None,
        }
    }

    fn search_result(
        id: &str,
        downloads: u64,
        likes: u64,
        modified: Option<&str>,
        created: Option<&str>,
        sizes: &[u64],
    ) -> HfRepoSearchResult {
        HfRepoSearchResult {
            repo: HfRepoSummary {
                id: id.into(),
                author: "test".into(),
                downloads,
                likes,
                trending_score: None,
                last_modified: modified.map(str::to_string),
                created_at: created.map(str::to_string),
                tags: Vec::new(),
                gated: false,
            },
            files: sizes
                .iter()
                .enumerate()
                .map(|(index, size)| HfGgufOptionSummary {
                    repo_id: id.into(),
                    display_name: format!("model-{index}.gguf"),
                    quant: Some("Q4_K_M".into()),
                    total_bytes: *size,
                    part_count: 1,
                    is_mmproj: false,
                    is_draft: false,
                    is_auxiliary: false,
                })
                .collect(),
            files_error: false,
            safetensors_total_bytes: None,
            safetensors_count: None,
        }
    }

    #[test]
    fn onnx_speech_models_download_with_their_companions() {
        let files = [
            file("README.md", 1),
            file("apptor-tiny-tts-at.onnx", 100),
            file("apptor-tiny-tts-at.json", 1),
            file("apptor-g2p-de.onnx", 50),
            file("apptor-g2p-de.json", 1),
            file("apptor-vocos-de.int8.onnx", 70),
            file("speak.py", 1),
            // the repository's browser demo keeps copies in a subfolder: not offered
            file("web/models/apptor-tiny-tts-at2.onnx", 100),
            file("web/models/apptor-tiny-tts-at2.json", 1),
        ];
        let (options, skip_gguf) = onnx_speech_options("apptor/apptor-tiny-tts-at", &files);
        assert!(!skip_gguf);
        assert_eq!(options.len(), 1);
        let o = &options[0];
        assert_eq!(o.display_name, "apptor-tiny-tts-at.onnx");
        assert_eq!(o.quant.as_deref(), Some("ONNX"));
        let names: Vec<&str> = o.parts.iter().map(|p| p.rfilename.as_str()).collect();
        assert_eq!(
            names,
            [
                "apptor-tiny-tts-at.onnx",
                "apptor-tiny-tts-at.json",
                "apptor-g2p-de.onnx",
                "apptor-g2p-de.json",
                "apptor-vocos-de.int8.onnx"
            ]
        );
        assert_eq!(o.total_bytes, 222);
        // without a letter-to-sound model nothing can be run
        let bare = [file("model.onnx", 1), file("model.json", 1)];
        assert!(onnx_speech_options("x/y", &bare).0.is_empty());
    }

    #[test]
    fn english_tiny_voca_downloads_only_onnx_and_phonemizer_and_preserves_layout() {
        let files = [
            file("README.md", 10),
            file("cost.png", 50),
            file("tiny-voca.pt", 18_000),
            file("gguf/tiny-voca-q8_0.gguf", 10_000),
            file("samples/F2-1.wav", 200),
            file("config.json", 2),
            file("onnx/model.onnx", 21_000),
            file("phonemizer/align.json", 30),
            file("phonemizer/g2p.json", 1),
            file("phonemizer/g2p.npz", 1_800),
            file("phonemizer/homographs.json", 50),
            file("phonemizer/lexicon.json", 1),
            file("phonemizer/lexicon.tsv", 3_400),
            file("phonemizer/LICENSE.cmudict", 2),
        ];
        let (options, skip_gguf) = onnx_speech_options("n4ze3m/tiny-voca", &files);
        assert!(skip_gguf, "custom tiny-voca GGUFs must not be offered");
        assert_eq!(options.len(), 1);
        let o = &options[0];
        assert_eq!(o.display_name, "onnx/model.onnx");
        assert_eq!(o.quant.as_deref(), Some("ONNX"));
        let names: Vec<&str> = o.parts.iter().map(|p| p.rfilename.as_str()).collect();
        assert_eq!(
            names,
            [
                "onnx/model.onnx",
                "config.json",
                "phonemizer/LICENSE.cmudict",
                "phonemizer/align.json",
                "phonemizer/g2p.json",
                "phonemizer/g2p.npz",
                "phonemizer/homographs.json",
                "phonemizer/lexicon.json",
                "phonemizer/lexicon.tsv",
            ]
        );
        assert_eq!(
            o.total_bytes,
            21_000 + 2 + 30 + 1 + 1_800 + 50 + 1 + 3_400 + 2
        );

        let dest = Path::new("/models/n4ze3m/tiny-voca");
        assert_eq!(
            part_dest_path(dest, o, &o.parts[0]).unwrap(),
            dest.join("onnx").join("model.onnx")
        );
        assert_eq!(
            part_dest_path(dest, o, &o.parts[1]).unwrap(),
            dest.join("config.json")
        );
        assert_eq!(
            part_dest_path(dest, o, &o.parts[8]).unwrap(),
            dest.join("phonemizer").join("lexicon.tsv")
        );
        for bad in [
            "..",
            "/..",
            "../../evil.onnx",
            r"..\..\evil.onnx",
            "C:evil.onnx",
            "",
        ] {
            assert!(
                part_dest_path(dest, o, &file(bad, 1)).is_err(),
                "expected invalid path error for {bad:?}"
            );
        }
        assert_eq!(
            repo_dest_dir(Path::new("/models"), "../evil/repo"),
            Path::new("/models/evil/repo")
        );

        // Missing required phonemizer file -> rejected.
        let incomplete = [
            file("config.json", 2),
            file("onnx/model.onnx", 21_000),
            file("phonemizer/lexicon.tsv", 3_400),
        ];
        assert!(
            onnx_speech_options("n4ze3m/tiny-voca", &incomplete)
                .0
                .is_empty()
        );
    }

    #[test]
    fn kokoro_exposes_quant_variants_and_bundles_voices_and_dizione_phonemizer() {
        let files = [
            file("README.md", 10_000),
            file("config.json", 44),
            file("tokenizer.json", 3_497),
            file("onnx/model.onnx", 325_532_232),
            file("onnx/model_fp16.onnx", 163_234_740),
            file("onnx/model_quantized.onnx", 92_361_116),
            file("onnx/model_q8f16.onnx", 86_033_585),
            file("voices/af_heart.bin", 522_240),
            file("voices/am_michael.bin", 522_240),
        ];
        let (mut options, skip_gguf) =
            onnx_speech_options("onnx-community/Kokoro-82M-v1.0-ONNX", &files);
        assert!(!skip_gguf);
        assert_eq!(options.len(), 4);
        options.sort_by_key(|o| o.total_bytes);

        let default_opt = &options[0];
        assert_eq!(default_opt.display_name, "onnx/model_q8f16.onnx");
        assert_eq!(default_opt.quant.as_deref(), Some("Q8F16"));
        assert!(default_opt.is_onnx());

        let int8 = options
            .iter()
            .find(|o| o.quant.as_deref() == Some("INT8"))
            .unwrap();
        assert_eq!(int8.display_name, "onnx/model_quantized.onnx");
        assert!(int8.is_onnx());

        let fp16 = options
            .iter()
            .find(|o| o.quant.as_deref() == Some("FP16"))
            .unwrap();
        assert_eq!(fp16.display_name, "onnx/model_fp16.onnx");

        let fp32 = options
            .iter()
            .find(|o| o.quant.as_deref() == Some("FP32"))
            .unwrap();
        assert_eq!(fp32.display_name, "onnx/model.onnx");

        // Verify companion parts include config, tokenizer, voices, and cross-repo phonemizer.
        let model_part = &int8.parts[0];
        assert_eq!(
            int8.download_url(model_part),
            "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/onnx/model_quantized.onnx"
        );
        let voice_part = int8
            .parts
            .iter()
            .find(|p| p.rfilename == "voices/af_heart.bin")
            .unwrap();
        assert_eq!(
            int8.download_url(voice_part),
            "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/af_heart.bin"
        );
        let lex_part = int8
            .parts
            .iter()
            .find(|p| p.rfilename == "phonemizer/lexicon.tsv")
            .unwrap();
        assert_eq!(
            int8.download_url(lex_part),
            "https://huggingface.co/n4ze3m/tiny-voca/resolve/main/phonemizer/lexicon.tsv"
        );
        let g2p_part = int8
            .parts
            .iter()
            .find(|p| p.rfilename == "phonemizer/g2p.npz")
            .unwrap();
        assert!(g2p_part.sha256.is_some());

        // Destination paths preserve onnx/, voices/, and phonemizer/ subdirectories safely.
        let dest = Path::new("/models/onnx-community/Kokoro-82M-v1.0-ONNX");
        assert_eq!(
            part_dest_path(dest, int8, model_part).unwrap(),
            dest.join("onnx").join("model_quantized.onnx")
        );
        assert_eq!(
            part_dest_path(dest, int8, voice_part).unwrap(),
            dest.join("voices").join("af_heart.bin")
        );
        assert_eq!(
            part_dest_path(dest, int8, lex_part).unwrap(),
            dest.join("phonemizer").join("lexicon.tsv")
        );
        assert!(part_dest_path(dest, int8, &file("../escape.bin", 1)).is_err());
    }

    #[test]
    fn groups_hf_split_paths() {
        assert_eq!(
            group_key_for_hf_path("Q4_K_M/Llama-3.3-70B-Q4_K_M-00001-of-00004.gguf"),
            "Llama-3.3-70B-Q4_K_M.gguf"
        );
        assert_eq!(
            group_key_for_hf_path("Qwen2.5-7B-Instruct-Q6_K.gguf"),
            "Qwen2.5-7B-Instruct-Q6_K.gguf"
        );
    }

    fn tree_file(path: &str, size: u64) -> RawTreeEntry {
        RawTreeEntry {
            entry_type: "file".to_string(),
            path: path.to_string(),
            size,
            lfs: None,
        }
    }

    #[test]
    fn is_safe_relative_hf_path_validates_paths() {
        assert!(is_safe_relative_hf_path("model-00001-of-00002.safetensors"));
        assert!(is_safe_relative_hf_path("config.json"));
        assert!(is_safe_relative_hf_path("subdir/file.json"));

        assert!(!is_safe_relative_hf_path(""));
        assert!(!is_safe_relative_hf_path("../secret"));
        assert!(!is_safe_relative_hf_path("a/../secret"));
        assert!(!is_safe_relative_hf_path("./config.json"));
        assert!(!is_safe_relative_hf_path("."));
        assert!(!is_safe_relative_hf_path(".."));
        assert!(!is_safe_relative_hf_path("/etc/passwd"));
        assert!(!is_safe_relative_hf_path(r"\etc\passwd"));
        assert!(!is_safe_relative_hf_path(r"a\b"));
        assert!(!is_safe_relative_hf_path("C:/x"));
        assert!(!is_safe_relative_hf_path("model\0.safetensors"));
    }

    #[test]
    fn is_valid_hf_repo_id_validates_owner_and_repo() {
        assert!(is_valid_hf_repo_id("Qwen/Qwen2.5-7B-Instruct"));
        assert!(is_valid_hf_repo_id("org_1/model.v2-GGUF"));
        assert!(is_valid_hf_repo_id("gpt2"));

        assert!(!is_valid_hf_repo_id(""));
        assert!(!is_valid_hf_repo_id("a/b/c"));
        assert!(!is_valid_hf_repo_id("/repo"));
        assert!(!is_valid_hf_repo_id("org/"));
        assert!(!is_valid_hf_repo_id("org/../repo"));
        assert!(!is_valid_hf_repo_id("org/repo?foo=bar"));
        assert!(!is_valid_hf_repo_id("org/repo#frag"));
        assert!(!is_valid_hf_repo_id("org/repo%2fbad"));
        assert!(!is_valid_hf_repo_id("org/repo name"));
        assert!(!is_valid_hf_repo_id("org\\repo"));
    }

    #[test]
    fn select_safetensors_repo_files_keeps_root_weights_and_companions() {
        let entries = vec![
            RawTreeEntry {
                entry_type: "directory".to_string(),
                path: "original".to_string(),
                size: 0,
                lfs: None,
            },
            tree_file("README.md", 10),
            tree_file(".gitattributes", 5),
            tree_file("pytorch_model.bin", 500),
            tree_file("banner.png", 42),
            tree_file("original/model.safetensors", 1000),
            tree_file("onnx/model.onnx", 800),
            tree_file("onnx/config.json", 12),
            tree_file("gguf/model-Q4_K_M.gguf", 600),
            tree_file("flax/flax_model.msgpack", 700),
            tree_file("tf/tf_model.h5", 700),
            RawTreeEntry {
                entry_type: "file".to_string(),
                path: "model-00002-of-00002.safetensors".to_string(),
                size: 0,
                lfs: Some(RawLfsInfo {
                    oid: Some("abc123".to_string()),
                    size: 2048,
                }),
            },
            tree_file("model-00001-of-00002.safetensors", 4096),
            tree_file("model.safetensors.index.json", 128),
            tree_file("config.json", 64),
            tree_file("tokenizer.json", 256),
            tree_file("tokenizer_config.json", 32),
            tree_file("chat_template.jinja", 16),
            tree_file("qwen.tiktoken", 99),
            tree_file("CONFIG.JSON", 1),
        ];

        let selected = select_safetensors_repo_files(&entries);
        let names: Vec<&str> = selected.iter().map(|p| p.rfilename.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "CONFIG.JSON",
                "chat_template.jinja",
                "config.json",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json",
                "qwen.tiktoken",
                "tokenizer.json",
                "tokenizer_config.json",
            ]
        );

        let shard2 = selected
            .iter()
            .find(|p| p.rfilename == "model-00002-of-00002.safetensors")
            .unwrap();
        assert_eq!(shard2.size, 2048);
        assert_eq!(shard2.sha256.as_deref(), Some("abc123"));
    }

    #[test]
    fn hub_auxiliary_paths_are_not_primary_models() {
        assert!(is_auxiliary_hf_path("MTP/dflash-model-Q4_K_M.gguf"));
        assert!(is_draft_hf_path("MTP/dflash-model-Q4_K_M.gguf"));
        assert!(is_draft_hf_path("MTP/model-draft.gguf"));
        assert!(is_draft_hf_path("Qwen3.5-9B-DFlash2-Q4_K_M.gguf"));
        assert!(is_auxiliary_hf_path("recompute/model-LoRA.gguf"));
        assert!(is_auxiliary_hf_path("model-Repair-LoRA.gguf"));
        assert!(is_auxiliary_hf_path("model-DenseOnly.gguf"));
        assert!(is_auxiliary_hf_path("patch-all/model-patch-all-5.gguf"));
        assert!(is_auxiliary_hf_path("mmproj-F16.gguf"));
        assert!(!is_draft_hf_path("recompute/model-LoRA.gguf"));
        assert!(!is_auxiliary_hf_path("Q4_K_M/model-Q4_K_M.gguf"));
        // Real model names containing substrings like "lora" or "repair" stay primary.
        assert!(!is_auxiliary_hf_path("Flora-7B-Q4_K_M.gguf"));
        assert!(!is_auxiliary_hf_path("Explora-8B-Instruct-Q4_K_M.gguf"));
        assert!(!is_auxiliary_hf_path("Qwen2.5-CodeRepair-7B-Q4_K_M.gguf"));
    }

    #[test]
    fn detailed_results_sort_by_size_and_activity() {
        let mut results = vec![
            search_result("unknown", 1, 1, None, None, &[]),
            search_result("large", 10, 20, None, None, &[8_000]),
            search_result("small", 30, 10, None, None, &[4_000, 2_000]),
        ];
        let json = serde_json::to_value(&results[0]).unwrap();
        assert_eq!(json["id"], "unknown");
        assert!(json["files"].is_array());
        assert!(json.get("repo").is_none());
        assert_eq!(json["files_error"], false);

        sort_search_results(
            &mut results,
            HfSearchFormat::Gguf,
            HfSearchSort::Size,
            HfSearchDirection::Asc,
        );
        assert_eq!(
            results
                .iter()
                .map(|r| r.repo.id.as_str())
                .collect::<Vec<_>>(),
            ["small", "large", "unknown"]
        );
        sort_search_results(
            &mut results,
            HfSearchFormat::Gguf,
            HfSearchSort::Size,
            HfSearchDirection::Desc,
        );
        assert_eq!(
            results
                .iter()
                .map(|r| r.repo.id.as_str())
                .collect::<Vec<_>>(),
            ["large", "small", "unknown"]
        );
        sort_search_results(
            &mut results,
            HfSearchFormat::Gguf,
            HfSearchSort::Likes,
            HfSearchDirection::Desc,
        );
        assert_eq!(results[0].repo.id, "large");
        sort_search_results(
            &mut results,
            HfSearchFormat::Gguf,
            HfSearchSort::Downloads,
            HfSearchDirection::Asc,
        );
        assert_eq!(results[0].repo.id, "unknown");
    }

    #[test]
    fn detailed_results_sort_by_dates_and_parse_hub_timestamps() {
        let mut results = vec![
            search_result(
                "old",
                0,
                0,
                Some("2026-01-01T00:00:00Z"),
                Some("2024-01-01T00:00:00Z"),
                &[1],
            ),
            search_result(
                "new",
                0,
                0,
                Some("2026-01-01T00:00:00.500Z"),
                Some("2026-01-01T00:00:00Z"),
                &[1],
            ),
        ];
        results[0].repo.trending_score = Some(12.5);
        results[1].repo.trending_score = Some(320.0);

        sort_search_results(
            &mut results,
            HfSearchFormat::Gguf,
            HfSearchSort::LastModified,
            HfSearchDirection::Desc,
        );
        assert_eq!(results[0].repo.id, "new");
        sort_search_results(
            &mut results,
            HfSearchFormat::Gguf,
            HfSearchSort::CreatedAt,
            HfSearchDirection::Asc,
        );
        assert_eq!(results[0].repo.id, "old");
        sort_search_results(
            &mut results,
            HfSearchFormat::Gguf,
            HfSearchSort::Trending,
            HfSearchDirection::Desc,
        );
        assert_eq!(results[0].repo.id, "new");

        let raw: RawHfModel = serde_json::from_str(
            r#"{"id":"org/model","downloads":42,"trendingScore":128.5,"lastModified":"2026-02-03T04:05:06Z","createdAt":"2026-01-02T03:04:05Z"}"#,
        )
        .unwrap();
        let summary = raw.into_summary();
        assert_eq!(summary.downloads, 42);
        assert_eq!(summary.trending_score, Some(128.5));
        assert_eq!(
            summary.last_modified.as_deref(),
            Some("2026-02-03T04:05:06Z")
        );
        assert_eq!(summary.created_at.as_deref(), Some("2026-01-02T03:04:05Z"));
    }

    #[test]
    fn is_valid_hf_revision_validates_refs() {
        for valid in [
            "main",
            "v1.0.0",
            "refs/pr/1",
            "release/2026-12_rc1",
            "abcdef0123456789",
            "a.b",
            "123",
        ] {
            assert!(is_valid_hf_revision(valid), "expected valid: {valid:?}");
        }
        let too_long = "a".repeat(129);
        let max_len = "a".repeat(128);
        assert!(is_valid_hf_revision(&max_len));

        for invalid in [
            "",
            ".",
            "..",
            "a/../b",
            "a..b",
            "a/./b",
            "/main",
            "main/",
            "refs//pr/1",
            "main branch",
            "main\t",
            "main?foo=1",
            "main#frag",
            "main\0",
            "main\\sub",
            "refs%2Fpr%2F1",
            &too_long,
        ] {
            assert!(
                !is_valid_hf_revision(invalid),
                "expected invalid: {invalid:?}"
            );
        }
    }

    #[test]
    fn encode_hf_revision_encodes_slashes() {
        assert_eq!(encode_hf_revision("main"), "main");
        assert_eq!(encode_hf_revision("refs/pr/1"), "refs%2Fpr%2F1");
        assert_eq!(encode_hf_revision("feature/v1.0"), "feature%2Fv1.0");
    }

    #[test]
    fn safetensors_repo_info_defaults_revision_to_main() {
        let json = r#"{
            "repo_id": "org/model",
            "files": [],
            "total_bytes": 100,
            "safetensors_count": 1,
            "has_config": true,
            "has_tokenizer": true
        }"#;
        let info: HfSafetensorsRepoInfo = serde_json::from_str(json).unwrap();
        assert_eq!(info.revision, "main");

        let with_rev = r#"{
            "repo_id": "org/model",
            "revision": "refs/pr/42",
            "files": [],
            "total_bytes": 100,
            "safetensors_count": 1,
            "has_config": true,
            "has_tokenizer": true
        }"#;
        let info_rev: HfSafetensorsRepoInfo = serde_json::from_str(with_rev).unwrap();
        assert_eq!(info_rev.revision, "refs/pr/42");
    }

    #[test]
    fn safetensors_search_sorts_by_size_with_unknown_and_zero_last() {
        let unknown = search_result("unknown", 1, 1, None, None, &[]);
        let mut zero = search_result("zero", 2, 2, None, None, &[]);
        zero.safetensors_total_bytes = Some(0);
        zero.safetensors_count = Some(0);
        let mut small = search_result("small", 3, 3, None, None, &[]);
        small.safetensors_total_bytes = Some(1_000);
        small.safetensors_count = Some(1);
        let mut large = search_result("large", 4, 4, None, None, &[]);
        large.safetensors_total_bytes = Some(9_000);
        large.safetensors_count = Some(2);

        let val = serde_json::to_value(&large).unwrap();
        assert_eq!(val["safetensors_total_bytes"], 9_000);
        assert_eq!(val["safetensors_count"], 2);
        assert_eq!(
            serde_json::to_string(&HfSearchFormat::Gguf).unwrap(),
            "\"gguf\""
        );
        assert_eq!(
            serde_json::to_string(&HfSearchFormat::Safetensors).unwrap(),
            "\"safetensors\""
        );
        assert_eq!(HfSearchFormat::default(), HfSearchFormat::Gguf);

        let mut results = vec![unknown, zero, large, small];
        sort_search_results(
            &mut results,
            HfSearchFormat::Safetensors,
            HfSearchSort::Size,
            HfSearchDirection::Asc,
        );
        let asc_ids: Vec<&str> = results.iter().map(|r| r.repo.id.as_str()).collect();
        assert_eq!(&asc_ids[..2], &["small", "large"]);
        assert!(asc_ids[2..].contains(&"unknown") && asc_ids[2..].contains(&"zero"));

        sort_search_results(
            &mut results,
            HfSearchFormat::Safetensors,
            HfSearchSort::Size,
            HfSearchDirection::Desc,
        );
        let desc_ids: Vec<&str> = results.iter().map(|r| r.repo.id.as_str()).collect();
        assert_eq!(&desc_ids[..2], &["large", "small"]);
        assert!(desc_ids[2..].contains(&"unknown") && desc_ids[2..].contains(&"zero"));

        // Deserializing older JSON without safetensors fields keeps them None.
        let legacy: HfRepoSearchResult = serde_json::from_str(
            r#"{"id":"org/old","author":"org","downloads":1,"likes":0,"last_modified":null,"tags":[],"gated":false}"#,
        )
        .unwrap();
        assert_eq!(legacy.safetensors_total_bytes, None);
        assert_eq!(legacy.safetensors_count, None);
    }

    #[test]
    fn parakeet_tdt_repos_expose_int8_fp16_and_fp32_with_exact_companions() {
        let files = [
            file(".gitattributes", 1579),
            file("README.md", 2582),
            file("config.json", 221),
            file("vocab.txt", 93_939),
            file("nemo128.onnx", 138_778),
            file("encoder-model.int8.onnx", 636_386_400),
            file("decoder_joint-model.int8.onnx", 30_045_854),
            file("encoder-model.fp16.onnx", 1_393_389_769),
            file("decoder_joint-model.fp16.onnx", 72_520_894),
            file("encoder-model.onnx", 3_410_015),
            file("encoder-model.onnx.data", 2_476_376_064),
            file("decoder_joint-model.onnx", 72_520_894),
        ];
        let (options, skip_gguf) =
            onnx_speech_options("istupakov/parakeet-tdt-0.6b-v3-onnx", &files);
        assert!(!skip_gguf);
        assert_eq!(options.len(), 3);

        let quants: Vec<Option<&str>> = options.iter().map(|o| o.quant.as_deref()).collect();
        assert_eq!(quants, [Some("INT8"), Some("FP16"), Some("FP32")]);
        assert!(options.iter().all(HfGgufOption::is_onnx));

        let int8 = &options[0];
        assert_eq!(int8.display_name, "parakeet-tdt-0.6b-v3-onnx-INT8");
        let int8_names: Vec<&str> = int8.parts.iter().map(|p| p.rfilename.as_str()).collect();
        assert_eq!(
            int8_names,
            [
                "encoder-model.int8.onnx",
                "decoder_joint-model.int8.onnx",
                "nemo128.onnx",
                "vocab.txt",
                "config.json",
            ]
        );
        assert_eq!(
            int8.total_bytes,
            636_386_400 + 30_045_854 + 138_778 + 93_939 + 221
        );

        let fp16 = &options[1];
        assert_eq!(fp16.display_name, "parakeet-tdt-0.6b-v3-onnx-FP16");
        let fp16_names: Vec<&str> = fp16.parts.iter().map(|p| p.rfilename.as_str()).collect();
        assert_eq!(
            fp16_names,
            [
                "encoder-model.fp16.onnx",
                "decoder_joint-model.fp16.onnx",
                "nemo128.onnx",
                "vocab.txt",
                "config.json",
            ]
        );

        let fp32 = &options[2];
        assert_eq!(fp32.display_name, "parakeet-tdt-0.6b-v3-onnx-FP32");
        let fp32_names: Vec<&str> = fp32.parts.iter().map(|p| p.rfilename.as_str()).collect();
        assert_eq!(
            fp32_names,
            [
                "encoder-model.onnx",
                "encoder-model.onnx.data",
                "decoder_joint-model.onnx",
                "nemo128.onnx",
                "vocab.txt",
                "config.json",
            ]
        );
        assert_eq!(
            fp32.total_bytes,
            3_410_015 + 2_476_376_064 + 72_520_894 + 138_778 + 93_939 + 221
        );

        // v2 repo also resolves cleanly.
        let v2_files = [
            file("config.json", 221),
            file("vocab.txt", 9_384),
            file("nemo128.onnx", 138_778),
            file("encoder-model.int8.onnx", 636_386_400),
            file("decoder_joint-model.int8.onnx", 16_218_774),
        ];
        let (v2_opts, _) = onnx_speech_options("istupakov/parakeet-tdt-0.6b-v2-onnx", &v2_files);
        assert_eq!(v2_opts.len(), 1);
        assert_eq!(v2_opts[0].display_name, "parakeet-tdt-0.6b-v2-onnx-INT8");
        assert_eq!(v2_opts[0].quant.as_deref(), Some("INT8"));
    }

    #[test]
    fn download_option_validate_rejects_untrusted_source_repo_and_bad_paths() {
        let mut ok = HfGgufOption {
            repo_id: "onnx-community/Kokoro-82M-v1.0-ONNX".into(),
            display_name: "model_quantized.onnx".into(),
            quant: Some("INT8".into()),
            total_bytes: 100,
            parts: vec![
                file("onnx/model_quantized.onnx", 50),
                HfFilePart {
                    rfilename: "phonemizer/lexicon.tsv".into(),
                    size: 50,
                    sha256: None,
                    source_repo: Some(DIZIONE_PHONEMIZER_REPO.into()),
                },
            ],
            is_mmproj: false,
            is_draft: false,
            is_auxiliary: false,
        };
        assert!(ok.validate().is_ok());

        // Arbitrary cross-repo override or URL injection must be rejected.
        ok.parts[1].source_repo = Some("../api/whoami-v2?".into());
        assert!(ok.validate().is_err());

        ok.parts[1].source_repo = Some("attacker/evil-repo".into());
        assert!(ok.validate().is_err());

        // Even allowlisted source_repo is restricted to phonemizer/* files.
        ok.parts[1].source_repo = Some(DIZIONE_PHONEMIZER_REPO.into());
        ok.parts[1].rfilename = "onnx/model.onnx".into();
        assert!(ok.validate().is_err());

        // Bad repo_id is rejected.
        ok.parts[1].rfilename = "phonemizer/lexicon.tsv".into();
        ok.repo_id = "../evil".into();
        assert!(ok.validate().is_err());
    }

    #[test]
    fn mlx_search_format_serializes_filters_and_sorts_by_size() {
        assert_eq!(
            serde_json::to_string(&HfSearchFormat::Mlx).unwrap(),
            "\"mlx\""
        );
        assert_eq!(HfSearchFormat::Mlx.hub_filter(), "mlx");

        let unknown = search_result("mlx-community/unknown", 1, 1, None, None, &[]);
        let mut small = search_result("mlx-community/small-4bit", 2, 2, None, None, &[]);
        small.safetensors_total_bytes = Some(2_000);
        small.safetensors_count = Some(1);
        let mut large = search_result("mlx-community/large-8bit", 3, 3, None, None, &[]);
        large.safetensors_total_bytes = Some(8_000);
        large.safetensors_count = Some(2);

        let mut results = vec![unknown, large, small];
        sort_search_results(
            &mut results,
            HfSearchFormat::Mlx,
            HfSearchSort::Size,
            HfSearchDirection::Asc,
        );
        let ids: Vec<&str> = results.iter().map(|r| r.repo.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "mlx-community/small-4bit",
                "mlx-community/large-8bit",
                "mlx-community/unknown"
            ]
        );
    }

    #[test]
    fn mlx_option_builder_infers_quant_and_filters_repos() {
        let entries = vec![
            tree_file("README.md", 10),
            tree_file("config.json", 120),
            tree_file("tokenizer.json", 50),
            tree_file("tokenizer_config.json", 30),
            tree_file("model.safetensors.index.json", 40),
            tree_file("model-00001-of-00002.safetensors", 500),
            tree_file("model-00002-of-00002.safetensors", 500),
            tree_file("original/ignored.safetensors", 9999),
        ];
        let parts = select_safetensors_repo_files(&entries);

        // mlx-community/ prefix + 4bit naming.
        let opt = build_mlx_option("mlx-community/Qwen3-8B-4bit", parts.clone(), &[], None)
            .expect("mlx option");
        assert_eq!(opt.display_name, "Qwen3-8B-4bit");
        assert_eq!(opt.quant.as_deref(), Some("MLX-4bit"));
        assert!(!opt.is_auxiliary);
        assert!(opt.is_mlx());
        assert!(!opt.is_onnx());
        assert_eq!(opt.total_bytes, 120 + 50 + 30 + 40 + 500 + 500);

        // Other bit suffixes, fp16/bf16, and plain MLX fallback.
        for (repo, expected) in [
            ("org/model-8bit", "MLX-8bit"),
            ("org/model-6bit", "MLX-6bit"),
            ("org/model-3bit", "MLX-3bit"),
            ("org/model-2bit", "MLX-2bit"),
            ("mlx-community/model-bf16", "MLX-BF16"),
            ("mlx-community/model-fp16", "MLX-FP16"),
            ("mlx-community/model", "MLX"),
        ] {
            let built = build_mlx_option(repo, parts.clone(), &[], None).unwrap();
            assert_eq!(built.quant.as_deref(), Some(expected), "for {repo}");
        }

        // quantization config and torch_dtype detection without name hints.
        let q_cfg = serde_json::json!({
            "model_type": "qwen3",
            "quantization": { "bits": 6, "group_size": 64 }
        });
        let from_cfg = build_mlx_option("custom/plain-repo", parts.clone(), &[], Some(&q_cfg))
            .expect("mlx option from quantization config");
        assert_eq!(from_cfg.quant.as_deref(), Some("MLX-6bit"));

        let bf16_cfg = serde_json::json!({
            "model_type": "llama",
            "torch_dtype": "bfloat16"
        });
        let from_tag = build_mlx_option(
            "custom/plain-repo",
            parts.clone(),
            &["mlx".to_string()],
            Some(&bf16_cfg),
        )
        .expect("mlx option from tag");
        assert_eq!(from_tag.quant.as_deref(), Some("MLX-BF16"));

        // Diffusers UNet component must be rejected.
        let sd_cfg = serde_json::json!({
            "model_type": "unet",
            "_class_name": "UNet2DConditionModel"
        });
        assert!(
            build_mlx_option("custom/sd-mlx", parts.clone(), &[], Some(&sd_cfg)).is_none(),
            "diffusers component must not be treated as MLX"
        );

        // Plain safetensors repo with no MLX signal is rejected.
        assert!(build_mlx_option("meta-llama/Llama-3-8B", parts, &[], None).is_none());

        // Missing config.json, weights, or tokenizer is rejected.
        let no_cfg = vec![
            tree_file("model.safetensors", 10),
            tree_file("tokenizer.json", 5),
        ];
        assert!(
            build_mlx_option(
                "mlx-community/no-cfg-4bit",
                select_safetensors_repo_files(&no_cfg),
                &[],
                None,
            )
            .is_none()
        );
        let no_weights = vec![tree_file("config.json", 10), tree_file("tokenizer.json", 5)];
        assert!(
            build_mlx_option(
                "mlx-community/no-weights-4bit",
                select_safetensors_repo_files(&no_weights),
                &[],
                None,
            )
            .is_none()
        );
        let no_tok = vec![
            tree_file("config.json", 10),
            tree_file("model.safetensors", 5),
        ];
        assert!(
            build_mlx_option(
                "mlx-community/no-tok-4bit",
                select_safetensors_repo_files(&no_tok),
                &[],
                None,
            )
            .is_none()
        );
    }

    #[test]
    fn mlx_option_estimate_fit_uses_weights_kv_and_compute_overhead() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let opt = HfGgufOption {
            repo_id: "mlx-community/Qwen3-8B-4bit".into(),
            display_name: "Qwen3-8B-4bit".into(),
            quant: Some("MLX-4bit".into()),
            total_bytes: 5 * GIB,
            parts: vec![
                file("config.json", 100),
                file("tokenizer.json", 100),
                file("model.safetensors", 5 * GIB - 200),
            ],
            is_mmproj: false,
            is_draft: false,
            is_auxiliary: false,
        };
        assert!(opt.is_mlx());
        assert!(!opt.is_onnx());

        let preset = LoadPreset {
            context_length: 8192,
            ..LoadPreset::default()
        };
        let fits = opt.estimate_fit(&preset, 16 * GIB, 16 * GIB);
        assert_eq!(fits.weights_bytes, 5 * GIB);
        assert!(fits.kv_cache_bytes > 0);
        assert!(fits.compute_overhead_bytes >= 512 * 1024 * 1024);
        assert_eq!(
            fits.total_required_bytes,
            fits.weights_bytes + fits.kv_cache_bytes + fits.compute_overhead_bytes
        );
        assert_eq!(fits.fit, enif_core::VramFitLevel::FullGpu);
        assert!(fits.moe_plan.is_none());

        let too_big = opt.estimate_fit(&preset, 4 * GIB, 64 * GIB);
        assert_eq!(too_big.fit, enif_core::VramFitLevel::TooLarge);

        let unknown = opt.estimate_fit(&preset, 0, 16 * GIB);
        assert_eq!(unknown.fit, enif_core::VramFitLevel::Unknown);
    }

    #[test]
    fn mlx_option_download_layout_is_detected_by_scan_models() {
        let root = std::env::temp_dir().join(format!("enif-hf-mlx-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();

        let entries = vec![
            tree_file("config.json", 10),
            tree_file("tokenizer.json", 2),
            tree_file("tokenizer_config.json", 2),
            tree_file("model.safetensors.index.json", 2),
            tree_file("model-00001-of-00002.safetensors", 5),
            tree_file("model-00002-of-00002.safetensors", 5),
            tree_file("README.md", 100),
        ];
        let cfg = serde_json::json!({
            "model_type": "qwen3",
            "quantization": { "bits": 4, "group_size": 64 },
            "num_hidden_layers": 36,
            "max_position_embeddings": 32768
        });
        let parts = select_safetensors_repo_files(&entries);
        let opt = build_mlx_option("mlx-community/Qwen3-8B-4bit", parts, &[], Some(&cfg))
            .expect("mlx option");
        opt.validate().expect("option validates");

        let dest_dir = repo_dest_dir(&root, &opt.repo_id);
        std::fs::create_dir_all(&dest_dir).unwrap();
        for part in &opt.parts {
            let dest = part_dest_path(&dest_dir, &opt, part).expect("safe dest path");
            let content = if part.rfilename == "config.json" {
                serde_json::to_vec(&cfg).unwrap()
            } else {
                b"{}".to_vec()
            };
            std::fs::write(&dest, content).unwrap();
        }

        let scanned = enif_core::scan_model_directories(std::slice::from_ref(&root));
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(scanned.len(), 1);
        let model = &scanned[0];
        assert_eq!(model.engine, enif_core::ModelEngine::Mlx);
        assert_eq!(model.id, "mlx-community/Qwen3-8B-4bit");
        assert_eq!(model.display_name, "Qwen3-8B-4bit");
        assert_eq!(model.quant.as_deref(), Some("MLX-4bit"));
        assert_eq!(
            model.source_repo.as_deref(),
            Some("mlx-community/Qwen3-8B-4bit")
        );
        assert_eq!(model.shard_paths.len(), 2);
    }

    #[test]
    fn select_safetensors_repo_files_includes_expanded_mlx_and_vlm_allowlist() {
        let entries = vec![
            tree_file("config.json", 10),
            tree_file("tekken.json", 10),
            tree_file("params.json", 10),
            tree_file("chat_template.json", 10),
            tree_file("sentencepiece.bpe.model", 10),
            tree_file("preprocessor_config.json", 10),
            tree_file("image_processor_config.json", 10),
            tree_file("video_processor_config.json", 10),
            tree_file("adapter_config.json", 10),
            tree_file("adapters.safetensors", 10),
            tree_file("README.md", 10),
        ];
        let selected = select_safetensors_repo_files(&entries);
        let names: Vec<&str> = selected.iter().map(|p| p.rfilename.as_str()).collect();
        for expected in [
            "tekken.json",
            "params.json",
            "chat_template.json",
            "sentencepiece.bpe.model",
            "preprocessor_config.json",
            "image_processor_config.json",
            "video_processor_config.json",
            "adapter_config.json",
            "adapters.safetensors",
        ] {
            assert!(names.contains(&expected), "missing {expected} in {names:?}");
        }
        assert!(!names.contains(&"README.md"));
        assert!(is_mlx_tokenizer_file("tekken.json"));
        assert!(is_mlx_tokenizer_file("sentencepiece.bpe.model"));
    }

    #[tokio::test]
    async fn send_with_range_recovery_restarts_on_http_416() {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut seen_ranges = Vec::new();
            for i in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let has_range = req.to_ascii_lowercase().contains("\r\nrange:");
                seen_ranges.push(has_range);
                let resp = if i == 0 && has_range {
                    "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                } else {
                    "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello"
                };
                sock.write_all(resp.as_bytes()).await.unwrap();
                sock.shutdown().await.unwrap();
            }
            seen_ranges
        });

        let root = std::env::temp_dir().join(format!("enif-hf-416-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let part_path = root.join("model.safetensors.part");
        std::fs::write(&part_path, b"stale-bytes").unwrap();

        let client = HfClient::new(None);
        let url = format!("http://{addr}/model.safetensors");
        let (resp, resumed) = send_with_range_recovery(&client, &url, &part_path, 11)
            .await
            .expect("should recover from 416");
        assert!(!resumed);
        assert!(!part_path.exists(), "stale .part file must be deleted");
        let body = resp.bytes().await.unwrap();
        assert_eq!(&body[..], b"hello");

        let seen_ranges = server.await.unwrap();
        assert_eq!(seen_ranges, vec![true, false]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn temp_stage_dir_cleans_up_on_drop_and_promotes_atomically() {
        let root = std::env::temp_dir().join(format!("enif-hf-stage-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();

        // Uncommitted stage directory is removed on drop.
        let abandoned_path = {
            let stage = TempStageDir::create(&root).await.unwrap();
            let p = stage.path.clone();
            assert!(p.exists());
            std::fs::write(p.join("partial.safetensors"), b"half").unwrap();
            p
        };
        assert!(!abandoned_path.exists());

        // Committed stage directory promotes all files into target dir.
        let dest = root.join("org").join("model");
        let stage = TempStageDir::create(&root).await.unwrap();
        let staged_cfg = stage.path.join("config.json");
        let staged_w = stage.path.join("model.safetensors");
        std::fs::write(&staged_cfg, b"{}").unwrap();
        std::fs::write(&staged_w, b"weights").unwrap();
        stage
            .promote_to(
                &dest,
                &[
                    (staged_cfg, dest.join("config.json")),
                    (staged_w, dest.join("model.safetensors")),
                ],
            )
            .await
            .unwrap();
        assert_eq!(std::fs::read(dest.join("config.json")).unwrap(), b"{}");
        assert_eq!(
            std::fs::read(dest.join("model.safetensors")).unwrap(),
            b"weights"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
