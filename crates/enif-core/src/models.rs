use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use walkdir::WalkDir;

use crate::gguf::{GgufMetadata, infer_quant_from_filename, parse_gguf_file};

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
}

impl LocalModel {
    pub fn architecture(&self) -> &str {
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
            .unwrap_or("GGUF")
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

    pub fn is_embedding(&self) -> bool {
        self.metadata.as_ref().is_some_and(|m| m.is_embedding_model)
    }

    pub fn is_rerank(&self) -> bool {
        self.metadata.as_ref().is_some_and(|m| m.is_rerank_model)
            || self.id.to_ascii_lowercase().contains("rerank")
    }

    pub fn supports_vision(&self) -> bool {
        self.mmproj_path.is_some() || self.metadata.as_ref().is_some_and(|m| m.supports_vision)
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

/// Scans one or more directories recursively for `.gguf` models, grouping multi-part shards
/// (`*-00001-of-00003.gguf`) and linking sibling `mmproj*.gguf` projectors automatically.
pub fn scan_model_directories(dirs: &[PathBuf]) -> Vec<LocalModel> {
    let mut gguf_files: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut mmproj_by_dir: BTreeMap<PathBuf, PathBuf> = BTreeMap::new();
    let mut draft_by_dir: BTreeMap<PathBuf, PathBuf> = BTreeMap::new();

    for root in dirs {
        if !root.exists() {
            continue;
        }
        for entry in WalkDir::new(root)
            .follow_links(true)
            .max_depth(6)
            .into_iter()
            .flatten()
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.into_path();
            let is_gguf = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            if !is_gguf {
                continue;
            }
            let file_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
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
            gguf_files.push((root.clone(), path));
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

        let metadata = parse_gguf_file(&primary_path).ok();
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
        let draft_path = find_aux(&draft_by_dir, &parent, &root, Some(DRAFT_DIR));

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
    let is_gguf = source
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if !is_gguf {
        return Err(ModelError::NotGguf(source.to_path_buf()));
    }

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
    let metadata = parse_gguf_file(&final_path).ok();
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
    })
}

fn parse_shard_stem(stem: &str) -> (String, Option<u32>) {
    // Matches suffixes like `-00001-of-00003`.
    if let Some(of_pos) = stem.rfind("-of-") {
        let total_part = &stem[of_pos + 4..];
        if total_part.len() == 5 && total_part.bytes().all(|b| b.is_ascii_digit()) {
            let prefix = &stem[..of_pos];
            if let Some(dash_pos) = prefix.rfind('-') {
                let idx_part = &prefix[dash_pos + 1..];
                if idx_part.len() == 5
                    && let Ok(idx) = idx_part.parse::<u32>()
                {
                    return (prefix[..dash_pos].to_string(), Some(idx));
                }
            }
        }
    }
    (stem.to_string(), None)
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
}
