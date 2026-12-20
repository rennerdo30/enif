//! Master-to-worker model copies. Only configured local model IDs are eligible.
//! Wire format: big-endian manifest length, JSON, then each file and its SHA-256.
use crate::{Controller, cluster::NodeHealth};
use enif_core::{ClusterNode, LocalModel};
use futures_util::TryStreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio_util::io::{ReaderStream, StreamReader};
use uuid::Uuid;

const CHUNK: usize = 256 * 1024;
const MAX_MANIFEST: usize = 128 * 1024;
const MAX_MANIFEST_FILES: usize = 512;
type Result<T> = std::result::Result<T, &'static str>;
#[derive(Serialize, Deserialize)]
struct Manifest {
    id: String,
    repo: Option<String>,
    files: Vec<(String, u64)>,
}

fn allowed_ext(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().rsplit('.').next(),
        Some(
            "gguf"
                | "bin"
                | "safetensors"
                | "ckpt"
                | "json"
                | "jinja"
                | "txt"
                | "model"
                | "tiktoken"
                | "onnx"
                | "data"
                | "npz"
                | "tsv"
        )
    )
}

fn safe_rel_path(rel: &str) -> bool {
    !rel.is_empty()
        && rel.len() <= 240
        && !rel.starts_with(['/', '\\'])
        && !rel.ends_with(['/', '\\'])
        && !rel.contains('\\')
        && !rel.contains(':')
        && !rel.contains('\0')
        && rel.split('/').all(safe)
}

fn rel_posix_path(root: &Path, path: &Path) -> Result<String> {
    let rel = path
        .strip_prefix(root)
        .map_err(|_| "Path outside model root")?;
    let mut parts = Vec::new();
    for c in rel.components() {
        match c {
            std::path::Component::Normal(s) => {
                parts.push(s.to_str().ok_or("Invalid name")?);
            }
            _ => return Err("Unsafe relative path"),
        }
    }
    let joined = parts.join("/");
    if !safe_rel_path(&joined) {
        return Err("Unsafe relative path");
    }
    Ok(joined)
}

fn verify_file_inside_root(canonical_root: &Path, path: &Path) -> Result<(PathBuf, u64)> {
    let sym_meta = path.symlink_metadata().map_err(|_| "Source file missing")?;
    let resolved = path
        .canonicalize()
        .map_err(|_| "Cannot resolve source path")?;
    if !resolved.starts_with(canonical_root) {
        return Err("Symlink outside model root");
    }
    let meta = if sym_meta.file_type().is_symlink() {
        std::fs::metadata(&resolved).map_err(|_| "Source file missing")?
    } else {
        sym_meta
    };
    if !meta.is_file() {
        return Err("Only regular model files can be copied");
    }
    Ok((resolved, meta.len()))
}

fn collect_mlx_files(root: &Path) -> Result<(Vec<(String, u64)>, Vec<PathBuf>)> {
    let canonical_root = root.canonicalize().map_err(|_| "Source folder missing")?;
    let mut stack = vec![canonical_root.clone()];
    let mut entries = Vec::new();
    while let Some(dir) = stack.pop() {
        let rd = std::fs::read_dir(&dir).map_err(|_| "Cannot read model folder")?;
        for item in rd {
            let item = item.map_err(|_| "Cannot read model folder")?;
            let path = item.path();
            let name = item.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if name_str.starts_with('.') {
                continue;
            }
            let sym_meta = path.symlink_metadata().map_err(|_| "Source file missing")?;
            let ft = sym_meta.file_type();
            if ft.is_symlink() {
                let target = path
                    .canonicalize()
                    .map_err(|_| "Symlink outside model root")?;
                if !target.starts_with(&canonical_root) {
                    return Err("Symlink outside model root");
                }
                let target_meta = std::fs::metadata(&target).map_err(|_| "Source file missing")?;
                if target_meta.is_file() && allowed_ext(name_str) {
                    let rel = rel_posix_path(&canonical_root, &path)?;
                    entries.push((rel, target_meta.len(), target));
                }
                continue;
            }
            if ft.is_dir() {
                stack.push(path);
            } else if ft.is_file() && allowed_ext(name_str) {
                let (resolved, len) = verify_file_inside_root(&canonical_root, &path)?;
                let rel = rel_posix_path(&canonical_root, &path)?;
                entries.push((rel, len, resolved));
            }
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries.dedup_by(|a, b| a.0.eq_ignore_ascii_case(&b.0));
    let mut files = Vec::with_capacity(entries.len());
    let mut paths = Vec::with_capacity(entries.len());
    for (rel, len, path) in entries {
        files.push((rel, len));
        paths.push(path);
    }
    Ok((files, paths))
}

fn push_if_file(out: &mut Vec<PathBuf>, path: PathBuf) {
    if path.is_file() {
        out.push(path);
    }
}

fn collect_onnx_files(m: &LocalModel) -> Result<(Vec<(String, u64)>, Vec<PathBuf>)> {
    let parent = m.path.parent().ok_or("Source file missing")?;
    let root = if parent
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("onnx"))
    {
        parent.parent().unwrap_or(parent)
    } else {
        parent
    };
    let canonical_root = root.canonicalize().map_err(|_| "Source folder missing")?;
    let mut raw_paths = vec![m.path.clone()];
    let ext_data = PathBuf::from(format!("{}.data", m.path.display()));
    push_if_file(&mut raw_paths, ext_data);

    if let Some(onnx) = &m.onnx {
        for opt in [&onnx.g2p_path, &onnx.vocoder_path] {
            if let Some(p) = opt {
                raw_paths.push(p.clone());
                let json = p.with_extension("json");
                push_if_file(&mut raw_paths, json);
            }
        }
        if let Some(p) = &onnx.config_path {
            raw_paths.push(p.clone());
        }
        if let Some(p) = &onnx.decoder_path {
            raw_paths.push(p.clone());
            let data = PathBuf::from(format!("{}.data", p.display()));
            push_if_file(&mut raw_paths, data);
        }
        if let Some(p) = &onnx.preprocessor_path {
            raw_paths.push(p.clone());
        }
        if let Some(p) = &onnx.vocab_path {
            raw_paths.push(p.clone());
        }
        if let Some(dir) = &onnx.phonemizer_dir
            && let Ok(rd) = std::fs::read_dir(dir)
        {
            for item in rd.flatten() {
                let p = item.path();
                if p.is_file() {
                    raw_paths.push(p);
                }
            }
        }
        if onnx.family == enif_core::OnnxFamily::Kokoro {
            push_if_file(&mut raw_paths, root.join("tokenizer.json"));
            let voices_dir = root.join("voices");
            if let Ok(rd) = std::fs::read_dir(voices_dir) {
                for item in rd.flatten() {
                    let p = item.path();
                    if p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("bin"))
                    {
                        raw_paths.push(p);
                    }
                }
            }
        }
    }

    let mut entries = Vec::new();
    for path in raw_paths {
        let (resolved, len) = verify_file_inside_root(&canonical_root, &path)?;
        let rel = rel_posix_path(&canonical_root, &resolved)?;
        entries.push((rel, len, resolved));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries.dedup_by(|a, b| a.0.eq_ignore_ascii_case(&b.0));
    let mut files = Vec::with_capacity(entries.len());
    let mut paths = Vec::with_capacity(entries.len());
    for (rel, len, path) in entries {
        files.push((rel, len));
        paths.push(path);
    }
    Ok((files, paths))
}
fn safe(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 240
        && !name.starts_with('.')
        && !name.ends_with([' ', '.'])
        && name
            .chars()
            .all(|c| c.is_alphanumeric() || " _-.()+".contains(c))
        && !matches!(
            name.split('.')
                .next()
                .unwrap_or_default()
                .trim()
                .to_ascii_uppercase()
                .as_str(),
            "CON"
                | "PRN"
                | "AUX"
                | "NUL"
                | "COM1"
                | "COM2"
                | "COM3"
                | "COM4"
                | "COM5"
                | "COM6"
                | "COM7"
                | "COM8"
                | "COM9"
                | "LPT1"
                | "LPT2"
                | "LPT3"
                | "LPT4"
                | "LPT5"
                | "LPT6"
                | "LPT7"
                | "LPT8"
                | "LPT9"
        )
}
impl Manifest {
    fn validate(&self) -> Result<u64> {
        if self.files.is_empty()
            || self.files.len() > MAX_MANIFEST_FILES
            || self
                .repo
                .as_ref()
                .is_some_and(|r| r.split('/').count() != 2 || !r.split('/').all(safe))
        {
            return Err("Invalid bundle");
        }
        let mut total = 0u64;
        let mut seen = std::collections::HashSet::new();
        // A rescan can run between individual shard downloads. Never publish a
        // partial group under the final ID, which would suppress future copies.
        let mut groups = std::collections::HashMap::new();
        for (name, len) in &self.files {
            if !safe_rel_path(name)
                || *len == 0
                || !seen.insert(name.to_lowercase())
                || !allowed_ext(name)
            {
                return Err("Unsupported or duplicate model file");
            }
            if let Some(stem) = name.to_ascii_lowercase().strip_suffix(".gguf")
                && let Some((base, index, count)) = enif_core::models::gguf_shard(stem)
            {
                let (expected, parts) = groups
                    .entry(base.to_owned())
                    .or_insert_with(|| (count, std::collections::HashSet::new()));
                if *expected != count || index == 0 || index > count || !parts.insert(index) {
                    return Err("Invalid shard numbering");
                }
            }
            total = total.checked_add(*len).ok_or("Invalid size")?;
        }
        if groups.iter().any(|(base, (count, parts))| {
            parts.len() != *count as usize || seen.contains(&format!("{base}.gguf"))
        }) {
            return Err("Incomplete or ambiguous model shards");
        }
        Ok(total)
    }

    fn local(m: &LocalModel) -> Result<(Self, Vec<PathBuf>)> {
        if m.variant_of.is_some() {
            return Err("Select the original model");
        }
        let (files, paths) = match m.engine {
            enif_core::ModelEngine::Mlx => collect_mlx_files(&m.path)?,
            enif_core::ModelEngine::Onnx => collect_onnx_files(m)?,
            _ => {
                let mut paths = m.shard_paths.clone();
                if paths.is_empty() {
                    paths.push(m.path.clone());
                }
                paths.extend(m.mmproj_path.iter().chain(m.draft_path.iter()).cloned());
                if let Some(s) = &m.sd_components {
                    paths.extend(
                        [
                            &s.clip_l_path,
                            &s.clip_g_path,
                            &s.vae_path,
                            &s.t5xxl_path,
                            &s.llm_path,
                        ]
                        .into_iter()
                        .flatten()
                        .cloned(),
                    );
                }
                paths.sort();
                paths.dedup();
                let mut files = vec![];
                for path in &paths {
                    let meta = path.symlink_metadata().map_err(|_| "Source file missing")?;
                    if !meta.is_file() {
                        return Err("Only regular model files can be copied");
                    }
                    files.push((
                        path.file_name()
                            .and_then(|n| n.to_str())
                            .ok_or("Invalid name")?
                            .to_owned(),
                        meta.len(),
                    ));
                }
                (files, paths)
            }
        };
        let manifest = Self {
            id: m.id.clone(),
            repo: m.source_repo.clone(),
            files,
        };
        manifest.validate()?;
        Ok((manifest, paths))
    }
}

async fn copy_exact(
    mut src: impl AsyncRead + Unpin,
    mut dst: impl AsyncWrite + Unpin,
    mut size: u64,
) -> Result<[u8; 32]> {
    let mut buf = vec![0; CHUNK];
    let mut hash = Sha256::new();
    while size > 0 {
        let n = size.min(CHUNK as u64) as usize;
        tokio::time::timeout(Duration::from_secs(90), src.read_exact(&mut buf[..n]))
            .await
            .map_err(|_| "Transfer stalled")?
            .map_err(|_| "Incomplete model")?;
        hash.update(&buf[..n]);
        dst.write_all(&buf[..n]).await.map_err(|_| "Write failed")?;
        size -= n as u64;
    }
    dst.flush().await.map_err(|_| "Write failed")?;
    Ok(hash.finalize().into())
}

async fn encode(m: &LocalModel, mut out: impl AsyncWrite + Unpin) -> Result<()> {
    let (manifest, paths) = Manifest::local(m)?;
    let header = serde_json::to_vec(&manifest).map_err(|_| "Invalid bundle")?;
    if header.len() > MAX_MANIFEST {
        return Err("Too many files");
    }
    out.write_u32(header.len() as u32)
        .await
        .map_err(|_| "Worker refused transfer")?;
    out.write_all(&header)
        .await
        .map_err(|_| "Worker refused transfer")?;
    for (path, (_, size)) in paths.iter().zip(manifest.files) {
        let file = tokio::fs::File::open(path)
            .await
            .map_err(|_| "Source file unavailable")?;
        let hash = copy_exact(file, &mut out, size).await?;
        out.write_all(&hash)
            .await
            .map_err(|_| "Connection closed")?;
    }
    out.shutdown().await.map_err(|_| "Transfer interrupted")
}

struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn available(root: &Path) -> Result<u64> {
    let disks = sysinfo::Disks::new_with_refreshed_list().map_err(|_| "Cannot query disk")?;
    disks
        .iter()
        .filter_map(|d| {
            let mount = d.mount_point().canonicalize().ok()?;
            root.starts_with(&mount)
                .then(|| (mount.components().count(), d.available_space()))
        })
        .max()
        .map(|(_, n)| n)
        .ok_or("Cannot check disk space")
}

pub(crate) async fn receive(c: &Controller, body: axum::body::Body) -> Result<()> {
    let mut src = StreamReader::new(body.into_data_stream().map_err(std::io::Error::other));
    let manifest = tokio::time::timeout(Duration::from_secs(30), async {
        let n = src.read_u32().await.map_err(|_| "Missing header")? as usize;
        if n > MAX_MANIFEST {
            return Err("Invalid header");
        }
        let mut bytes = vec![0; n];
        src.read_exact(&mut bytes)
            .await
            .map_err(|_| "Missing manifest")?;
        serde_json::from_slice::<Manifest>(&bytes).map_err(|_| "Invalid manifest")
    })
    .await
    .map_err(|_| "Header timeout")??;
    let size = manifest.validate()?;
    let cfg = c.config().await;
    if !cfg.cluster.accept_replicas {
        return Err("Replication disabled");
    }
    let exists = || async {
        c.state()
            .models
            .read()
            .await
            .iter()
            .any(|m| m.id.eq_ignore_ascii_case(&manifest.id))
    };
    if exists().await {
        return Err("Model already exists");
    }
    let root = cfg.models_dir.clone();
    tokio::fs::create_dir_all(&root)
        .await
        .map_err(|_| "Cannot create model directory")?;
    let root = root
        .canonicalize()
        .map_err(|_| "Cannot open model directory")?;
    let disk = root.clone();
    let free = tokio::task::spawn_blocking(move || available(&disk))
        .await
        .map_err(|_| "Disk check failed")??;
    if size > free.saturating_sub(2 << 30) {
        return Err("Insufficient free disk space");
    }
    let uuid = Uuid::new_v4();
    let tmp = root.join(format!(".enif-incoming-{uuid}"));
    std::fs::create_dir(&tmp).map_err(|_| "Cannot stage model")?;
    let stage = Stage(tmp);
    let mut folder = stage.0.clone();
    let mut parent = root.clone();
    if let Some(repo) = &manifest.repo {
        for segment in repo.split('/') {
            folder.push(segment);
            parent.push(segment);
            std::fs::create_dir(&folder).map_err(|_| "Cannot create folder")?;
        }
    }
    let canonical_folder = folder
        .canonicalize()
        .map_err(|_| "Cannot open staging folder")?;
    for (name, len) in &manifest.files {
        if !safe_rel_path(name) {
            return Err("Invalid file path");
        }
        let target = folder.join(name);
        if let Some(target_parent) = target.parent()
            && target_parent != folder
        {
            tokio::fs::create_dir_all(target_parent)
                .await
                .map_err(|_| "Cannot create folder")?;
            let resolved_parent = target_parent
                .canonicalize()
                .map_err(|_| "Cannot open folder")?;
            if !resolved_parent.starts_with(&canonical_folder) {
                return Err("Path escapes model folder");
            }
        }
        let mut file = tokio::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&target)
            .await
            .map_err(|_| "Cannot create model file")?;
        let hash = copy_exact(&mut src, &mut file, *len).await?;
        let mut expected = [0; 32];
        src.read_exact(&mut expected)
            .await
            .map_err(|_| "Missing checksum")?;
        if hash != expected {
            return Err("Checksum mismatch");
        }
        file.sync_all().await.map_err(|_| "Write failed")?;
    }
    if !matches!(
        tokio::time::timeout(Duration::from_secs(30), src.read(&mut [0])).await,
        Ok(Ok(0))
    ) {
        return Err("Extra data");
    }
    let scan = stage.0.clone();
    let models = tokio::task::spawn_blocking(move || enif_core::scan_model_directories(&[scan]))
        .await
        .map_err(|_| "Invalid model")?;
    let [model] = models.as_slice() else {
        return Err("Expected one model");
    };
    if model.id != manifest.id || Manifest::local(model)?.0.files.len() != manifest.files.len() {
        return Err("Unexpected model files");
    }
    let latest = c.config().await;
    if !latest.cluster.accept_replicas || cfg.models_dir != latest.models_dir || exists().await {
        return Err("Worker library changed");
    }
    if let Some(repo) = &manifest.repo {
        let mut path = root.clone();
        for part in repo.split('/') {
            path.push(part);
            if let Err(e) = std::fs::create_dir(&path)
                && e.kind() != std::io::ErrorKind::AlreadyExists
            {
                return Err("Cannot create repository");
            }
            if path.canonicalize().ok().as_ref() != Some(&path) {
                return Err("Repository path is redirected");
            }
        }
    }
    let dest = parent.join(format!("enif-{uuid}"));
    if dest.exists() {
        return Err("Model folder already exists");
    }
    std::fs::rename(folder, dest).map_err(|_| "Cannot publish bundle")?;
    c.rescan_models().await;
    Ok(())
}

async fn send(node: &ClusterNode, model: &LocalModel) -> Result<()> {
    let key = node
        .api_key
        .as_ref()
        .filter(|s| !s.is_empty())
        .ok_or("Missing worker key")?;
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(86400))
        .build()
        .map_err(|_| "Cannot initialize transfer")?;
    let (read, write) = tokio::io::duplex(CHUNK);
    let upload = client
        .post(format!(
            "{}/api/cluster/replicas",
            node.url.trim_end_matches('/')
        ))
        .bearer_auth(key)
        .body(reqwest::Body::wrap_stream(ReaderStream::with_capacity(
            read, CHUNK,
        )))
        .send();
    let response = async {
        let response = upload.await.map_err(|_| "Worker unreachable")?;
        match response.status().as_u16() {
            200 => Ok(()),
            401 | 403 => Err("Enable replica imports and check the worker key"),
            404 => Err("Worker does not support replication"),
            _ => Err("Worker rejected the bundle. Check capacity and model ID"),
        }
    };
    tokio::try_join!(biased; response,encode(model,write)).map(|_| ())
}

pub(crate) async fn run(c: Controller) {
    let state = c.state();
    let mut retry = std::collections::HashMap::new();
    let status = |name: &str, msg: String| {
        if let Ok(mut statuses) = state.cluster.transfers.lock() {
            statuses.insert(name.to_owned(), msg);
        }
    };
    while !state.scheduler.closed() {
        tokio::time::sleep(Duration::from_secs(10)).await;
        let cfg = c.config().await;
        if !cfg.cluster.enabled || !c.gateway_status().running {
            continue;
        }
        let view = state.cluster.view(&cfg).await;
        retry.retain(|_, until| *until > std::time::Instant::now());
        for node in &cfg.cluster.nodes {
            let Some(worker) = view
                .nodes
                .iter()
                .find(|w| w.name == node.name && w.health == NodeHealth::Online && node.enabled)
            else {
                continue;
            };
            let mut next = None;
            for id in &node.replicate {
                if worker.models.iter().any(|m| m.id.eq_ignore_ascii_case(id))
                    || retry.contains_key(&(node.name.clone(), id.clone()))
                {
                    continue;
                }
                let model = state
                    .models
                    .read()
                    .await
                    .iter()
                    .find(|m| m.id == *id && m.variant_of.is_none())
                    .cloned();
                if let Some(model) = model {
                    next = Some(model);
                    break;
                }
                status(&node.name, format!("Source unavailable · {id}"));
            }
            let Some(model) = next else { continue };
            status(&node.name, format!("Copying · {}", model.id));
            let active = send(node, &model);
            tokio::pin!(active);
            let result = loop {
                tokio::select! {
                    result=&mut active=>break result,
                    _=tokio::time::sleep(Duration::from_secs(1))=>{
                        let current=c.config().await;
                        if state.scheduler.closed() || !c.gateway_status().running || !current.cluster.enabled || !current.cluster.nodes.contains(node){break Err("Transfer cancelled")}
                    }
                }
            };
            let delay = if result.is_ok() { 30 } else { 300 };
            retry.insert(
                (node.name.clone(), model.id.clone()),
                std::time::Instant::now() + Duration::from_secs(delay),
            );
            status(
                &node.name,
                format!("{} · {}", result.err().unwrap_or("Verified"), model.id),
            );
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ControllerOptions,
        auth::{AuthService, store::KeyScope},
    };
    use std::sync::Arc;

    fn node(path: &Path) -> Controller {
        let mut cfg = enif_core::AppConfig {
            models_dir: path.join("models"),
            ..Default::default()
        };
        cfg.server.host = "127.0.0.1".into();
        cfg.server.port = 0;
        cfg.web.enabled = true;
        Controller::new(
            cfg,
            Arc::new(AuthService::open(path.join("test.json")).unwrap()),
            ControllerOptions {
                persist_config: false,
            },
        )
    }

    #[test]
    fn rejects_unsafe_names() {
        for name in [
            "..", "foo/bar", r"..\x", "E:escape", "CON.gguf", ".hidden", "foo.",
        ] {
            assert!(!safe(name))
        }
        assert!(safe("weights-Q4_K_M.gguf"));
    }

    #[test]
    fn release_guard_rejects_incomplete_shard_sets() {
        let check = |names: &[&str]| {
            Manifest {
                id: "weights".into(),
                repo: None,
                files: names
                    .iter()
                    .map(|name| (format!("{name}.gguf"), 1))
                    .collect(),
            }
            .validate()
        };
        let a = "weights-00001-of-00002";
        let b = "weights-00002-of-00002";
        assert!(check(&[a]).is_err());
        assert!(check(&[b]).is_err());
        assert!(check(&[a, a]).is_err());
        assert!(check(&[a, "weights-00002-of-00003"]).is_err());
        assert!(check(&[a, "weights-00000-of-00002"]).is_err());
        assert!(check(&[a, "weights-00003-of-00002"]).is_err());
        assert!(check(&[a, b, "weights"]).is_err());
        assert!(check(&[b, a, "mmproj-F16"]).is_ok());
        assert!(check(&["weights"]).is_ok());
    }

    #[tokio::test]
    async fn automatic_replication() {
        let dir = std::env::temp_dir().join(format!("enif-copy-{}", Uuid::new_v4()));
        let repo = dir.join("source/models/example/demo");
        std::fs::create_dir_all(&repo).unwrap();
        let _cleanup = Stage(dir.clone());
        let first = "Demo-7B-Q4_K_M-00001-of-00002.gguf";
        std::fs::write(repo.join(first), vec![42; CHUNK + 512]).unwrap();
        std::fs::write(repo.join("Demo-7B-Q4_K_M-00002-of-00002.gguf"), b"second").unwrap();
        std::fs::write(repo.join("mmproj-F16.gguf"), b"projector").unwrap();
        let master = node(&dir.join("source"));
        let worker = node(&dir.join("worker"));
        let url = worker.start_gateway(None).await.unwrap();
        let record = master.state().models.read().await[0].clone();
        let key = |scope| {
            worker
                .auth()
                .write(|d| Ok(d.create_api_key("test", scope, None, None)))
                .unwrap()
                .1
        };
        let n = ClusterNode {
            name: "test".into(),
            url: url.trim_end_matches("/v1").into(),
            api_key: Some(key(KeyScope::Operator)),
            replicate: vec![record.id.clone()],
            enabled: true,
        };
        assert!(send(&n, &record).await.is_err());
        let mut cfg = worker.config().await;
        cfg.cluster.accept_replicas = true;
        worker.update_config(cfg).await.unwrap();
        let mut viewer = n.clone();
        viewer.api_key = Some(key(KeyScope::Viewer));
        assert!(send(&viewer, &record).await.is_err());
        let mut data = vec![];
        encode(&record, &mut data).await.unwrap();
        *data.last_mut().unwrap() ^= 1;
        assert_eq!(
            receive(&worker, data.into()).await.unwrap_err(),
            "Checksum mismatch"
        );
        assert!(worker.rescan_models().await.is_empty());
        let mut cfg = master.config().await;
        cfg.cluster.enabled = true;
        cfg.cluster.nodes.push(n.clone());
        master.start_gateway(Some(cfg)).await.unwrap();
        let poller = master
            .state()
            .cluster
            .spawn_poller(master.state().config.clone());
        let copies = tokio::spawn(run(master.clone()));
        for _ in 0..65 {
            if !worker.state().models.read().await.is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        copies.abort();
        poller.abort();
        let loaded = worker.rescan_models().await;
        assert_eq!(
            loaded.len(),
            1,
            "{:?}",
            master.state().cluster.transfers.lock().unwrap()
        );
        assert_eq!(loaded[0].id, record.id);
        assert_eq!(loaded[0].shard_paths.len(), 2);
        assert_eq!(
            std::fs::read(loaded[0].mmproj_path.as_ref().unwrap()).unwrap(),
            b"projector"
        );
        std::fs::write(repo.join(first), b"changed").unwrap();
        assert!(send(&n, &record).await.is_err());
        assert_eq!(
            std::fs::read(&loaded[0].path).unwrap(),
            vec![42; CHUNK + 512]
        );
        master.shutdown().await;
        worker.shutdown().await;
    }

    #[test]
    fn mlx_manifest_validates_relative_paths_and_rejects_traversal() {
        let ok = Manifest {
            id: "mlx-community/Qwen3-8B-4bit".into(),
            repo: Some("mlx-community/Qwen3-8B-4bit".into()),
            files: vec![
                ("config.json".into(), 10),
                ("model.safetensors".into(), 100),
                ("chat_template.jinja".into(), 20),
                ("tokenizer.model".into(), 30),
                ("qwen.tiktoken".into(), 40),
                ("vocab.txt".into(), 50),
                ("adapters/adapters.safetensors".into(), 60),
                ("voices/af_heart.bin".into(), 70),
            ],
        };
        assert_eq!(ok.validate().unwrap(), 380);

        for bad in [
            "../secret.json",
            "adapters/../secret.json",
            "/etc/config.json",
            r"adapters\file.json",
            "C:/evil.json",
            ".hidden/config.json",
            "bad.exe",
        ] {
            let m = Manifest {
                id: "mlx/bad".into(),
                repo: None,
                files: vec![(bad.into(), 10)],
            };
            assert!(m.validate().is_err(), "expected error for {bad:?}");
        }

        // Local MLX folder collection preserves relative paths and skips dotfiles/README.
        let dir = std::env::temp_dir().join(format!("enif-repl-mlx-{}", Uuid::new_v4()));
        let _cleanup = Stage(dir.clone());
        let model_dir = dir.join("mlx-model");
        std::fs::create_dir_all(model_dir.join("adapters")).unwrap();
        std::fs::write(model_dir.join("config.json"), b"{}").unwrap();
        std::fs::write(model_dir.join("model.safetensors"), b"w").unwrap();
        std::fs::write(model_dir.join("chat_template.jinja"), b"t").unwrap();
        std::fs::write(model_dir.join("README.md"), b"ignored").unwrap();
        std::fs::write(model_dir.join(".DS_Store"), b"ignored").unwrap();
        std::fs::write(model_dir.join("adapters/adapter_config.json"), b"{}").unwrap();

        let model = LocalModel {
            id: "org/mlx-model".into(),
            display_name: "mlx-model".into(),
            path: model_dir.clone(),
            shard_paths: vec![model_dir.join("model.safetensors")],
            total_bytes: 1,
            modified_at: None,
            quant: Some("MLX-4bit".into()),
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: Some("org/mlx-model".into()),
            engine: enif_core::ModelEngine::Mlx,
            sd_components: None,
            onnx: None,
        };
        let (manifest, _paths) = Manifest::local(&model).unwrap();
        let names: Vec<&str> = manifest.files.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "adapters/adapter_config.json",
                "chat_template.jinja",
                "config.json",
                "model.safetensors",
            ]
        );

        #[cfg(unix)]
        {
            let outside = dir.join("outside.json");
            std::fs::write(&outside, b"secret").unwrap();
            std::os::unix::fs::symlink(&outside, model_dir.join("escape.json")).unwrap();
            assert_eq!(
                Manifest::local(&model).unwrap_err(),
                "Symlink outside model root"
            );
        }
    }

    #[test]
    fn onnx_manifest_collects_companion_files() {
        let dir = std::env::temp_dir().join(format!("enif-repl-onnx-{}", Uuid::new_v4()));
        let _cleanup = Stage(dir.clone());
        let repo = dir.join("kokoro");
        std::fs::create_dir_all(repo.join("onnx")).unwrap();
        std::fs::create_dir_all(repo.join("voices")).unwrap();
        std::fs::create_dir_all(repo.join("phonemizer")).unwrap();
        std::fs::write(repo.join("onnx/model.onnx"), b"model").unwrap();
        std::fs::write(repo.join("config.json"), b"{}").unwrap();
        std::fs::write(repo.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(repo.join("voices/af_heart.bin"), b"voice").unwrap();
        std::fs::write(repo.join("phonemizer/lexicon.tsv"), b"lex").unwrap();

        let model = LocalModel {
            id: "onnx-community/Kokoro-82M-v1.0-ONNX".into(),
            display_name: "Kokoro".into(),
            path: repo.join("onnx/model.onnx"),
            shard_paths: vec![repo.join("onnx/model.onnx")],
            total_bytes: 5,
            modified_at: None,
            quant: Some("FP32".into()),
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: Some("onnx-community/Kokoro-82M-v1.0-ONNX".into()),
            engine: enif_core::ModelEngine::Onnx,
            sd_components: None,
            onnx: Some(enif_core::OnnxSpeechModel {
                family: enif_core::OnnxFamily::Kokoro,
                task: enif_core::OnnxFamily::Kokoro.task(),
                voices: vec!["af_heart".into()],
                sample_rate: 24_000,
                accent: false,
                g2p_path: None,
                vocoder_path: None,
                phonemizer_dir: Some(repo.join("phonemizer")),
                config_path: Some(repo.join("config.json")),
                decoder_path: None,
                preprocessor_path: None,
                vocab_path: None,
                multilingual: None,
                companion_bytes: 0,
            }),
        };
        let (manifest, _paths) = Manifest::local(&model).unwrap();
        let names: Vec<&str> = manifest.files.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "config.json",
                "onnx/model.onnx",
                "phonemizer/lexicon.tsv",
                "tokenizer.json",
                "voices/af_heart.bin",
            ]
        );
    }
}
