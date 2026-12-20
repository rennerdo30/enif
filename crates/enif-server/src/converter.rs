//! Model conversion and quantization job runner (GGUF quant, Safetensors→GGUF, Safetensors→MLX).
//!
//! Runs one active conversion job at a time inside `<models_dir>/.enif-convert-<id>`, streaming
//! throttled progress and capped logs via [`ControlEvent::Convert`], verifying outputs before
//! atomic promotion into `models_dir`, and cleaning up scratch/temporary files on all exits.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use enif_core::{
    ConversionKind, ImatrixConfig, MlxQuantConfig, ModelEngine, QuantPlanEstimate, QuantRecipe,
    SafetensorsOutType, SafetensorsSource, TensorTypeOverride, VramFitLevel,
    estimate_quantized_bytes, estimate_safetensors_plan, estimate_vram_fit, is_valid_gguf_quant,
    is_valid_tensor_pattern, parse_gguf_file, plan_gguf_quant,
};
use enif_hf::{HfError, HfSafetensorsRepoInfo};
use enif_runtime::{discover_converter_tools, free_disk_bytes};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::sync::Notify;
use uuid::Uuid;

use crate::control::Controller;

const MAX_LOG_LINES: usize = 100;
const MAX_OUTPUT_NAME_LEN: usize = 120;
const PROGRESS_EMIT_DELTA: f32 = 0.02;
const PROGRESS_EMIT_INTERVAL: Duration = Duration::from_millis(250);
const FIT_SERVER_SWEEP: &[&str] = &[
    "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_XS", "Q2_K",
];

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Built-in ~4 KB calibration corpus covering prose, code, JSON, math, and multilingual text.
const DEFAULT_CALIBRATION_TEXT: &str = r#"Distributed inference servers balance memory bandwidth, compute throughput, and tail latency across heterogeneous hardware. When a model exceeds device memory, selective layer offloading and lower-bit quantization trade minimal perplexity degradation for substantially higher tokens per second. Accurate importance matrices measure activation magnitudes on diverse inputs so sensitive projections preserve dynamic range while bulk feed-forward weights compress cleanly into four-bit or three-bit blocks.

Practical engineering requires checking invariants at every boundary. Validate paths before touching the filesystem, prefer atomic write-then-rename promotion for artifacts, and ensure every background subprocess can be cancelled cleanly without leaving orphan handles behind. Structured telemetry should capture phase transitions, queue depth, active slots, and failure reasons while keeping memory usage strictly bounded via ring buffers.

```rust
use std::collections::HashMap;

pub fn rolling_mean(samples: &[f64], window: usize) -> Vec<f64> {
    if window == 0 || samples.is_empty() {
        return Vec::new();
    }
    let mut sum = 0.0;
    let mut out = Vec::with_capacity(samples.len());
    for (i, &x) in samples.iter().enumerate() {
        sum += x;
        if i >= window {
            sum -= samples[i - window];
        }
        let denom = (i + 1).min(window) as f64;
        out.push(sum / denom);
    }
    out
}

pub fn histogram(values: &[&str]) -> HashMap<&str, usize> {
    let mut counts = HashMap::new();
    for &v in values {
        *counts.entry(v).or_insert(0) += 1;
    }
    counts
}
```

```python
from dataclasses import dataclass
from typing import Iterable

@dataclass(frozen=True)
class MatrixShape:
    rows: int
    cols: int

    def elements(self) -> int:
        return self.rows * self.cols

def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / ((na ** 0.5) * (nb ** 0.5))
```

```typescript
export interface PagedResult<T> {
  items: T[];
  nextCursor: string | null;
  total: number;
}

export function clamp(value: number, min: number, max: number): number {
  if (Number.isNaN(value)) return min;
  return Math.min(max, Math.max(min, value));
}
```

```json
{
  "service": "local-inference-node",
  "version": 3,
  "limits": { "max_concurrent_jobs": 1, "max_log_lines": 100, "timeout_secs": 3600 },
  "quantization": {
    "targets": ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M"],
    "keep_sensitive_tensors": true,
    "calibration_chunks": 64
  },
  "metrics": { "prefill_tps": 1420.5, "decode_tps": 48.2, "vram_budget_gib": 23.0 }
}
```

Mathematics and probability: For a vector x in R^d, the root-mean-square normalization computes RMSNorm(x) = x / sqrt((1/d) * sum_{i=1}^d x_i^2 + eps) * gamma. Softmax maps logits z_i to probabilities p_i = exp(z_i - max_j z_j) / sum_k exp(z_k - max_j z_j), preserving numerical stability under finite-precision arithmetic. Given a linear transformation y = W x with Gaussian weight quantization error e, the output variance perturbation is proportional to E[e^2] * E[x^2], which motivates weighting quantization error by the second moment of incoming activations.

Bayes theorem relates posterior belief to likelihood and prior: P(H | E) = P(E | H) P(H) / P(E). When summing independent random variables, the mean adds linearly and the variance adds linearly, so the standard deviation grows with the square root of the sample count. In gradient descent with momentum, v_{t+1} = beta * v_t + (1 - beta) * g_t smooths noisy stochastic updates across steps.

Deutsch / English summary: Ein lokaler Modellserver soll zuverlässig, nachvollziehbar und ressourcenschonend arbeiten. Bevor ein großes Modell quantisiert wird, prüft das System den verfügbaren Speicherplatz, wählt eine passende Zielgenauigkeit und überprüft die erzeugte Datei auf gültige Kopfdaten. Bei einem Abbruch werden laufende Unterprozesse sofort beendet und temporäre Dateien vollständig entfernt, damit keine beschädigten Modelle in der Bibliothek verbleiben.
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvertPhase {
    Queued,
    Downloading,
    Converting,
    Imatrix,
    Quantizing,
    Verifying,
    Done,
    Cancelled,
    Failed,
}

impl ConvertPhase {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Cancelled | Self::Failed)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvertJobStatus {
    pub id: Uuid,
    pub kind: ConversionKind,
    pub source_label: String,
    pub target_label: String,
    pub phase: ConvertPhase,
    pub progress: f32,
    pub step_label: String,
    pub output_path: Option<PathBuf>,
    pub output_bytes: Option<u64>,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    pub error: Option<String>,
    pub logs: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConvertRequest {
    pub kind: ConversionKind,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub source: Option<SafetensorsSource>,
    #[serde(default)]
    pub out_type: SafetensorsOutType,
    #[serde(default)]
    pub quantize_after: bool,
    #[serde(default)]
    pub recipe: QuantRecipe,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub tensor_type_rules: Vec<TensorTypeOverride>,
    #[serde(default)]
    pub imatrix: ImatrixConfig,
    #[serde(default)]
    pub mlx: MlxQuantConfig,
    #[serde(default)]
    pub threads: Option<u32>,
    #[serde(default)]
    pub allow_requantize: bool,
    #[serde(default)]
    pub delete_source: bool,
    #[serde(default)]
    pub keep_intermediate: bool,
    #[serde(default)]
    pub keep_source_download: bool,
    #[serde(default)]
    pub output_name: Option<String>,
}

pub type ConvertPlanRequest = ConvertRequest;

#[derive(Debug, thiserror::Error)]
pub enum ConvertError {
    #[error("A conversion job is already running")]
    AlreadyRunning,
    #[error("The server is busy; pause active inference before GPU-heavy conversion steps")]
    ServerBusy,
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    BadRequest(String),
    #[error("{0}")]
    ToolMissing(String),
    #[error("{0}")]
    Unsupported(String),
    #[error("Insufficient disk space: need {needed} bytes, only {available} bytes available")]
    InsufficientDiskSpace { needed: u64, available: u64 },
    #[error("{0}")]
    Internal(String),
}

enum JobFailure {
    Cancelled,
    Failed(String),
}

struct EmitState {
    phase: ConvertPhase,
    progress: f32,
    at: Instant,
}

struct ConvertJob {
    status: Mutex<ConvertJobStatus>,
    last_emit: Mutex<Option<EmitState>>,
    cancelled: AtomicBool,
    running: AtomicBool,
    cancel: Notify,
}

struct RunningGuard<'a>(&'a AtomicBool);
impl Drop for RunningGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

impl ConvertJob {
    fn snapshot(&self) -> Option<ConvertJobStatus> {
        self.status.lock().ok().map(|s| s.clone())
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    fn push_log_inner(status: &mut ConvertJobStatus, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        status.logs.push(trimmed.to_string());
        if status.logs.len() > MAX_LOG_LINES {
            let excess = status.logs.len() - MAX_LOG_LINES;
            status.logs.drain(..excess);
        }
    }

    fn maybe_emit(&self, controller: &Controller, snapshot: ConvertJobStatus, force: bool) {
        let should_emit = {
            let Ok(mut last) = self.last_emit.lock() else {
                return;
            };
            let emit = force
                || match &*last {
                    None => true,
                    Some(prev) => {
                        prev.phase != snapshot.phase
                            || (snapshot.progress - prev.progress).abs() >= PROGRESS_EMIT_DELTA
                            || prev.at.elapsed() >= PROGRESS_EMIT_INTERVAL
                    }
                };
            if emit {
                *last = Some(EmitState {
                    phase: snapshot.phase,
                    progress: snapshot.progress,
                    at: Instant::now(),
                });
            }
            emit
        };
        if should_emit {
            controller.emit_convert(snapshot);
        }
    }

    fn set_phase(
        &self,
        controller: &Controller,
        phase: ConvertPhase,
        progress: f32,
        step_label: impl Into<String>,
    ) {
        let snap = {
            let Ok(mut s) = self.status.lock() else {
                return;
            };
            if s.phase.is_terminal() {
                return;
            }
            s.phase = phase;
            s.progress = progress.clamp(0.0, 1.0);
            s.step_label = step_label.into();
            s.clone()
        };
        self.maybe_emit(controller, snap, true);
    }

    fn set_progress(&self, controller: &Controller, progress: f32, step_label: Option<String>) {
        let snap = {
            let Ok(mut s) = self.status.lock() else {
                return;
            };
            if s.phase.is_terminal() {
                return;
            }
            s.progress = progress.clamp(0.0, 1.0);
            if let Some(label) = step_label {
                s.step_label = label;
            }
            s.clone()
        };
        self.maybe_emit(controller, snap, false);
    }

    fn record_line(
        &self,
        controller: &Controller,
        line: &str,
        progress_parser: Option<fn(&str) -> Option<f32>>,
        base: f32,
        span: f32,
    ) {
        let snap = {
            let Ok(mut s) = self.status.lock() else {
                return;
            };
            if s.phase.is_terminal() {
                return;
            }
            Self::push_log_inner(&mut s, line);
            if let Some(parser) = progress_parser
                && let Some(p) = parser(line)
            {
                let scaled = (base + p.clamp(0.0, 1.0) * span).clamp(0.0, 1.0);
                if scaled > s.progress {
                    s.progress = scaled;
                }
            }
            s.clone()
        };
        self.maybe_emit(controller, snap, false);
    }

    fn finish_ok(&self, controller: &Controller, output_path: PathBuf, output_bytes: u64) {
        let snap = {
            let Ok(mut s) = self.status.lock() else {
                return;
            };
            if s.phase.is_terminal() {
                return;
            }
            s.phase = ConvertPhase::Done;
            s.progress = 1.0;
            s.step_label = "Completed".to_string();
            s.output_path = Some(output_path);
            s.output_bytes = Some(output_bytes);
            s.finished_at = Some(Utc::now());
            s.clone()
        };
        self.maybe_emit(controller, snap, true);
    }

    fn finish_cancelled(&self, controller: &Controller) {
        let snap = {
            let Ok(mut s) = self.status.lock() else {
                return;
            };
            if s.phase.is_terminal() {
                return;
            }
            s.phase = ConvertPhase::Cancelled;
            s.step_label = "Cancelled".to_string();
            s.finished_at = Some(Utc::now());
            s.clone()
        };
        self.maybe_emit(controller, snap, true);
    }

    fn finish_failed(&self, controller: &Controller, error: String) {
        let snap = {
            let Ok(mut s) = self.status.lock() else {
                return;
            };
            if s.phase.is_terminal() {
                return;
            }
            Self::push_log_inner(&mut s, &error);
            s.phase = ConvertPhase::Failed;
            s.step_label = "Failed".to_string();
            s.error = Some(error);
            s.finished_at = Some(Utc::now());
            s.clone()
        };
        self.maybe_emit(controller, snap, true);
    }
}

/// Validates a base output filename (no separators, traversal, leading dot, or special chars).
pub fn sanitize_output_name(raw: &str) -> Result<String, ConvertError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ConvertError::BadRequest(
            "Output name cannot be empty".to_string(),
        ));
    }
    if trimmed.len() > MAX_OUTPUT_NAME_LEN {
        return Err(ConvertError::BadRequest(format!(
            "Output name exceeds {MAX_OUTPUT_NAME_LEN} characters"
        )));
    }
    if trimmed == "."
        || trimmed == ".."
        || trimmed.starts_with('.')
        || trimmed.ends_with('.')
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(':')
        || trimmed.contains('\0')
    {
        return Err(ConvertError::BadRequest(
            "Output name contains forbidden path characters".to_string(),
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(ConvertError::BadRequest(
            "Output name may only contain ASCII letters, digits, '-', '_', and '.'".to_string(),
        ));
    }
    let stem = trimmed
        .split('.')
        .next()
        .unwrap_or(trimmed)
        .to_ascii_uppercase();
    if matches!(
        stem.as_str(),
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
    ) {
        return Err(ConvertError::BadRequest(
            "Output name uses a reserved device name".to_string(),
        ));
    }
    Ok(trimmed.to_string())
}

fn strip_gguf_suffix(name: &str) -> &str {
    let trimmed = name.trim();
    if trimmed.len() > 5 && trimmed[trimmed.len() - 5..].eq_ignore_ascii_case(".gguf") {
        &trimmed[..trimmed.len() - 5]
    } else {
        trimmed
    }
}

fn normalize_name_fragment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
            out.push(c);
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches(|c| c == '.' || c == '-');
    let mut compact = String::with_capacity(trimmed.len());
    let mut prev_dot = false;
    for c in trimmed.chars() {
        if c == '.' && prev_dot {
            continue;
        }
        prev_dot = c == '.';
        compact.push(c);
    }
    let capped: String = compact.chars().take(MAX_OUTPUT_NAME_LEN).collect();
    if capped.is_empty() {
        "converted-model".to_string()
    } else {
        capped
    }
}

fn parse_bracket_ratio(line: &str) -> Option<f32> {
    let mut search = line;
    while let Some(open) = search.find('[') {
        let rest = &search[open + 1..];
        let Some(close) = rest.find(']') else {
            break;
        };
        let inside = &rest[..close];
        if let Some((left, right)) = inside.split_once('/') {
            let num_str = left.trim();
            let den_str = right.trim();
            if !num_str.is_empty()
                && !den_str.is_empty()
                && num_str.bytes().all(|b| b.is_ascii_digit())
                && den_str.bytes().all(|b| b.is_ascii_digit())
                && let (Ok(num), Ok(den)) = (num_str.parse::<u64>(), den_str.parse::<u64>())
                && den > 0
                && num <= den
            {
                return Some(((num as f64) / (den as f64)).clamp(0.0, 1.0) as f32);
            }
        }
        search = &rest[close + 1..];
    }
    None
}

fn parse_chunk_ratio(line: &str) -> Option<f32> {
    let lower = line.to_ascii_lowercase();
    let idx = lower.find("chunk")?;
    let tail = lower[idx + "chunk".len()..].trim_start();
    let mut parts = tail.split_whitespace();
    let token = parts.next()?.trim_matches(|c| matches!(c, ':' | ',' | ')'));
    let (left, right) = token.split_once('/')?;
    let num: u64 = left.trim().parse().ok()?;
    let den: u64 = right.trim().parse().ok()?;
    if den > 0 && num <= den {
        Some(((num as f64) / (den as f64)).clamp(0.0, 1.0) as f32)
    } else {
        None
    }
}

fn parse_percent(line: &str) -> Option<f32> {
    let bytes = line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b != b'%' {
            continue;
        }
        let mut start = i;
        while start > 0 && (bytes[start - 1].is_ascii_digit() || bytes[start - 1] == b'.') {
            start -= 1;
        }
        if start == i {
            continue;
        }
        let num_str = &line[start..i];
        if let Ok(val) = num_str.parse::<f64>()
            && (0.0..=100.0).contains(&val)
        {
            return Some((val / 100.0).clamp(0.0, 1.0) as f32);
        }
    }
    None
}

/// Parses `llama-quantize` progress lines such as `[  42/ 291]` or `[42/291]`.
pub fn parse_quantize_progress(line: &str) -> Option<f32> {
    parse_bracket_ratio(line)
}

/// Parses `llama-imatrix` progress lines such as `compute_imatrix: ... [12/64]` or `chunk 12/64`.
pub fn parse_imatrix_progress(line: &str) -> Option<f32> {
    parse_bracket_ratio(line).or_else(|| parse_chunk_ratio(line))
}

/// Parses `convert_hf_to_gguf.py` progress lines such as `Writing:  45%|`, `45%`, or `[  42/ 291]`.
pub fn parse_convert_progress(line: &str) -> Option<f32> {
    parse_percent(line).or_else(|| parse_bracket_ratio(line))
}

/// Builds `llama-quantize` CLI arguments with option flags strictly before positional args.
pub fn build_llama_quantize_args(
    input: &Path,
    output: &Path,
    quant: &str,
    tensor_type_rules: &[TensorTypeOverride],
    imatrix_path: Option<&Path>,
    allow_requantize: bool,
    threads: Option<u32>,
) -> Vec<String> {
    let mut args = Vec::new();
    if allow_requantize {
        args.push("--allow-requantize".to_string());
    }
    if let Some(im) = imatrix_path {
        args.push("--imatrix".to_string());
        args.push(im.to_string_lossy().into_owned());
    }
    for rule in tensor_type_rules {
        args.push("--tensor-type".to_string());
        args.push(format!("{}={}", rule.pattern, rule.quant_type));
    }
    args.push(input.to_string_lossy().into_owned());
    args.push(output.to_string_lossy().into_owned());
    args.push(quant.to_string());
    if let Some(t) = threads
        && t > 0
    {
        args.push(t.to_string());
    }
    args
}

/// Validates quant name, tensor-type overrides, MLX options, and imatrix parameters.
fn validate_request_params(req: &ConvertRequest) -> Result<(), ConvertError> {
    if let Some(q) = req
        .quant
        .as_deref()
        .map(str::trim)
        .filter(|q| !q.is_empty())
        && !is_valid_gguf_quant(q)
    {
        return Err(ConvertError::BadRequest(format!(
            "Unsupported GGUF quantization type '{q}'"
        )));
    }
    for rule in &req.tensor_type_rules {
        if !is_valid_tensor_pattern(&rule.pattern) {
            return Err(ConvertError::BadRequest(format!(
                "Invalid tensor pattern '{}'",
                rule.pattern
            )));
        }
        if !is_valid_gguf_quant(&rule.quant_type) {
            return Err(ConvertError::BadRequest(format!(
                "Unsupported tensor quantization type '{}'",
                rule.quant_type
            )));
        }
    }
    if req.kind == ConversionKind::SafetensorsToMlx {
        req.mlx.validate().map_err(ConvertError::BadRequest)?;
    }
    if req.imatrix.chunks == Some(0) {
        return Err(ConvertError::BadRequest(
            "imatrix chunks must be greater than 0".to_string(),
        ));
    }
    if req.imatrix.ctx_size == Some(0) {
        return Err(ConvertError::BadRequest(
            "imatrix ctx_size must be greater than 0".to_string(),
        ));
    }
    if let Some(calib) = &req.imatrix.calibration_file {
        if !calib.exists() {
            return Err(ConvertError::NotFound(format!(
                "Calibration file not found: {}",
                calib.display()
            )));
        }
        if !calib.is_file() {
            return Err(ConvertError::BadRequest(format!(
                "Calibration path is not a file: {}",
                calib.display()
            )));
        }
    }
    if let Some(raw) = &req.output_name {
        let base = if req.kind == ConversionKind::SafetensorsToMlx {
            raw.trim()
        } else {
            strip_gguf_suffix(raw)
        };
        sanitize_output_name(base)?;
    }
    Ok(())
}

fn server_busy(controller: &Controller) -> bool {
    let snap = controller.state().scheduler.snapshot();
    snap.models.iter().any(|m| m.in_flight > 0) || !snap.queue.is_empty()
}

fn sum_dir_bytes(dir: &Path) -> std::io::Result<u64> {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in std::fs::read_dir(&current)? {
            let entry = entry?;
            let meta = entry.metadata()?;
            if meta.is_dir() {
                stack.push(entry.path());
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    Ok(total)
}

fn map_hf_error(err: HfError) -> ConvertError {
    match err {
        HfError::ApiStatus(404, msg) => ConvertError::NotFound(msg),
        HfError::ApiStatus(400, msg) => ConvertError::BadRequest(msg),
        other => ConvertError::Internal(format!("Hugging Face request failed: {other}")),
    }
}

enum ResolvedSource {
    LocalModel(Box<enif_core::LocalModel>),
    HuggingFace(HfSafetensorsRepoInfo),
    LocalDir { path: PathBuf },
}

async fn resolve_plan_internal(
    controller: &Controller,
    req: &ConvertRequest,
) -> Result<(QuantPlanEstimate, ResolvedSource), ConvertError> {
    validate_request_params(req)?;
    let cfg = controller.config().await;
    let hw = controller.state().hardware.read().await.clone();
    let free_disk = free_disk_bytes(&cfg.models_dir);

    match req.kind {
        ConversionKind::QuantizeGguf => {
            let model_id = req
                .model_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ConvertError::BadRequest("model_id is required for quantize_gguf".to_string())
                })?;
            let model = {
                let models = controller.state().models.read().await;
                crate::gateway::find_local_model(&models, model_id).cloned()
            }
            .ok_or_else(|| ConvertError::NotFound(format!("Model '{model_id}' not found")))?;
            if model.engine != ModelEngine::LlamaCpp {
                return Err(ConvertError::BadRequest(format!(
                    "Model '{}' uses {} engine; only GGUF models can be quantized",
                    model.id,
                    model.engine.short_name()
                )));
            }
            let preset = cfg.preset_for(&model.id);
            let plan = plan_gguf_quant(
                &model,
                &preset,
                req.recipe,
                req.quant.as_deref(),
                &req.tensor_type_rules,
                hw.total_vram_bytes(),
                hw.ram_available_bytes,
                free_disk,
            );
            Ok((plan, ResolvedSource::LocalModel(Box::new(model))))
        }
        ConversionKind::SafetensorsToGguf | ConversionKind::SafetensorsToMlx => {
            let source = req.source.as_ref().ok_or_else(|| {
                ConvertError::BadRequest(
                    "source is required for Safetensors conversions".to_string(),
                )
            })?;
            let (source_bytes, is_remote_hf, resolved) = match source {
                SafetensorsSource::HuggingFace { repo_id, revision } => {
                    let repo = repo_id.trim();
                    if repo.is_empty() {
                        return Err(ConvertError::BadRequest(
                            "Hugging Face repo_id cannot be empty".to_string(),
                        ));
                    }
                    let rev = revision.as_deref().map(str::trim).filter(|r| !r.is_empty());
                    if let Some(r) = rev
                        && !enif_hf::is_valid_hf_revision(r)
                    {
                        return Err(ConvertError::BadRequest(format!(
                            "Invalid Hugging Face revision '{r}'"
                        )));
                    }
                    let hf = controller.hf_client();
                    let info = hf
                        .inspect_safetensors_repo(repo, rev)
                        .await
                        .map_err(map_hf_error)?;
                    if info.safetensors_count == 0 {
                        return Err(ConvertError::BadRequest(format!(
                            "Repository '{repo}' contains no root-level .safetensors files"
                        )));
                    }
                    let bytes = info.total_bytes;
                    (bytes, true, ResolvedSource::HuggingFace(info))
                }
                SafetensorsSource::LocalDir { path } => {
                    if !path.exists() {
                        return Err(ConvertError::NotFound(format!(
                            "Source directory not found: {}",
                            path.display()
                        )));
                    }
                    if !path.is_dir() {
                        return Err(ConvertError::BadRequest(format!(
                            "Source path is not a directory: {}",
                            path.display()
                        )));
                    }
                    let path_clone = path.clone();
                    let bytes = tokio::task::spawn_blocking(move || sum_dir_bytes(&path_clone))
                        .await
                        .map_err(|e| ConvertError::Internal(e.to_string()))?
                        .map_err(|e| {
                            ConvertError::Internal(format!("Failed to read source directory: {e}"))
                        })?;
                    (
                        bytes,
                        false,
                        ResolvedSource::LocalDir { path: path.clone() },
                    )
                }
            };

            let mut plan = if req.kind == ConversionKind::SafetensorsToMlx {
                estimate_safetensors_plan(
                    source_bytes,
                    req.kind,
                    req.out_type,
                    None,
                    req.recipe,
                    Some(&req.mlx),
                    is_remote_hf,
                    free_disk,
                )
            } else {
                let target_quant = if req.quantize_after {
                    let explicit = req
                        .quant
                        .as_deref()
                        .map(str::trim)
                        .filter(|q| !q.is_empty());
                    Some(match explicit {
                        Some(q) => q.to_ascii_uppercase(),
                        None if req.recipe == QuantRecipe::FitServer => {
                            let mut best_partial: Option<&'static str> = None;
                            let mut best_full: Option<&'static str> = None;
                            for &cand in FIT_SERVER_SWEEP {
                                let est = estimate_quantized_bytes(
                                    source_bytes,
                                    Some("BF16"),
                                    cand,
                                    false,
                                    QuantRecipe::FitServer,
                                );
                                let fit = estimate_vram_fit(
                                    est,
                                    None,
                                    &cfg.default_preset,
                                    hw.total_vram_bytes(),
                                    hw.ram_available_bytes,
                                )
                                .fit;
                                if fit == VramFitLevel::FullGpu {
                                    best_full = Some(cand);
                                    break;
                                }
                                if fit == VramFitLevel::PartialOffload && best_partial.is_none() {
                                    best_partial = Some(cand);
                                }
                            }
                            best_full.or(best_partial).unwrap_or("Q4_K_M").to_string()
                        }
                        None if req.recipe == QuantRecipe::SmartMoeDynamic => "IQ4_XS".to_string(),
                        None => "Q4_K_M".to_string(),
                    })
                } else {
                    None
                };

                let mut est = estimate_safetensors_plan(
                    source_bytes,
                    req.kind,
                    req.out_type,
                    target_quant.as_deref(),
                    req.recipe,
                    None,
                    is_remote_hf,
                    free_disk,
                );
                if req.quantize_after
                    && req.recipe == QuantRecipe::Custom
                    && !req.tensor_type_rules.is_empty()
                {
                    est.tensor_type_rules = req.tensor_type_rules.clone();
                }
                est.estimated_fit = estimate_vram_fit(
                    est.estimated_output_bytes,
                    None,
                    &cfg.default_preset,
                    hw.total_vram_bytes(),
                    hw.ram_available_bytes,
                )
                .fit;
                est
            };

            if req.kind == ConversionKind::SafetensorsToMlx {
                plan.estimated_fit = estimate_mlx_fit(
                    plan.estimated_output_bytes,
                    &cfg.default_preset,
                    hw.total_vram_bytes(),
                );
            }

            Ok((plan, resolved))
        }
    }
}

/// Estimates VRAM fit for an MLX conversion output without GGUF partial offload.
pub fn estimate_mlx_fit(
    output_bytes: u64,
    preset: &enif_core::LoadPreset,
    available_vram_bytes: u64,
) -> VramFitLevel {
    if available_vram_bytes == 0 {
        return VramFitLevel::Unknown;
    }
    const MIB: u64 = 1024 * 1024;
    let ctx = u64::from(preset.context_length.max(512));
    let kv_bpe = match preset.mlx_kv_bits {
        Some(bits) if (1..=16).contains(&bits) => f64::from(bits) / 8.0 * 1.1,
        _ => 2.0,
    };
    let scale = ctx as f64 / 8192.0;
    let kv_cache_bytes =
        (((output_bytes as f64) * 0.12 * scale * (kv_bpe / 2.0)) as u64).max(64 * MIB);
    let cache_headroom = preset
        .mlx_cache_limit_mib
        .map(|m| u64::from(m).saturating_mul(MIB))
        .unwrap_or(512 * MIB);
    let compute_overhead_bytes = (output_bytes * 15 / 100).max(cache_headroom);
    let total_required_bytes = output_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(compute_overhead_bytes);
    if total_required_bytes <= (available_vram_bytes as f64 * 0.95) as u64 {
        VramFitLevel::FullGpu
    } else {
        VramFitLevel::TooLarge
    }
}

/// Builds `mlx_lm.convert` CLI arguments honoring `quantize`, `q_mode`, `quant_predicate`,
/// `dtype`, and `trust_remote_code`.
pub fn build_mlx_convert_args(src_dir: &Path, out_dir: &Path, cfg: &MlxQuantConfig) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        "mlx_lm.convert".to_string(),
        "--hf-path".to_string(),
        src_dir.to_string_lossy().into_owned(),
        "--mlx-path".to_string(),
        out_dir.to_string_lossy().into_owned(),
    ];
    if cfg.quantize {
        args.push("-q".to_string());
        args.push("--q-bits".to_string());
        args.push(cfg.bits.to_string());
        args.push("--q-group-size".to_string());
        args.push(cfg.group_size.to_string());
        if let Some(mode) = cfg
            .q_mode
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            args.push("--q-mode".to_string());
            args.push(mode.to_ascii_lowercase());
        }
        if let Some(pred) = cfg
            .quant_predicate
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            args.push("--quant-predicate".to_string());
            args.push(pred.to_ascii_lowercase());
        }
    }
    if let Some(dtype) = cfg
        .dtype
        .as_deref()
        .map(str::trim)
        .filter(|d| !d.is_empty())
    {
        args.push("--dtype".to_string());
        args.push(dtype.to_ascii_lowercase());
    }
    if cfg.trust_remote_code {
        args.push("--trust-remote-code".to_string());
    }
    args
}

fn default_output_base(
    req: &ConvertRequest,
    resolved: &ResolvedSource,
    quant_label: &str,
) -> String {
    let stem = match resolved {
        ResolvedSource::LocalModel(m) => {
            let base = m.path.file_stem().and_then(|s| s.to_str()).unwrap_or(&m.id);
            normalize_name_fragment(base)
        }
        ResolvedSource::HuggingFace(info) => {
            let tail = info.repo_id.rsplit('/').next().unwrap_or(&info.repo_id);
            normalize_name_fragment(tail)
        }
        ResolvedSource::LocalDir { path } => {
            let tail = path.file_name().and_then(|s| s.to_str()).unwrap_or("model");
            normalize_name_fragment(tail)
        }
    };
    let suffix = match req.kind {
        ConversionKind::SafetensorsToMlx if req.mlx.quantize => {
            format!("-mlx-{}bit", req.mlx.bits)
        }
        ConversionKind::SafetensorsToMlx => {
            let dtype = req
                .mlx
                .dtype
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| normalize_name_fragment(&s.to_ascii_lowercase()))
                .unwrap_or_else(|| "unquantized".to_string());
            format!("-mlx-{dtype}")
        }
        _ => format!("-{}", normalize_name_fragment(quant_label)),
    };
    let max_stem = MAX_OUTPUT_NAME_LEN.saturating_sub(suffix.len()).max(1);
    let trimmed_stem: String = stem.chars().take(max_stem).collect();
    let candidate = format!("{trimmed_stem}{suffix}");
    sanitize_output_name(&candidate).unwrap_or_else(|_| "converted-model".to_string())
}

fn source_label_for(resolved: &ResolvedSource) -> String {
    match resolved {
        ResolvedSource::LocalModel(m) => m.id.clone(),
        ResolvedSource::HuggingFace(info) => info.repo_id.clone(),
        ResolvedSource::LocalDir { path, .. } => path.display().to_string(),
    }
}

fn verify_mlx_output(dir: &Path) -> Result<u64, JobFailure> {
    let config_path = dir.join("config.json");
    if !config_path.is_file() {
        return Err(JobFailure::Failed(
            "MLX output verification failed: missing config.json".to_string(),
        ));
    }
    let mut safetensors_found = false;
    let entries = std::fs::read_dir(dir)
        .map_err(|e| JobFailure::Failed(format!("MLX output verification failed: {e}")))?;
    for entry in entries {
        let entry = entry
            .map_err(|e| JobFailure::Failed(format!("MLX output verification failed: {e}")))?;
        if entry.path().is_file()
            && entry
                .path()
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        {
            safetensors_found = true;
            break;
        }
    }
    if !safetensors_found {
        return Err(JobFailure::Failed(
            "MLX output verification failed: no .safetensors files produced".to_string(),
        ));
    }
    sum_dir_bytes(dir)
        .map_err(|e| JobFailure::Failed(format!("MLX output verification failed: {e}")))
}

async fn read_stream_chunks<R>(
    mut reader: R,
    job: Arc<ConvertJob>,
    controller: Controller,
    progress_parser: Option<fn(&str) -> Option<f32>>,
    base: f32,
    span: f32,
) where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut buf = [0u8; 4096];
    let mut pending = Vec::<u8>::new();
    loop {
        match reader.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                for &b in &buf[..n] {
                    if b == b'\n' || b == b'\r' {
                        if !pending.is_empty() {
                            let line = String::from_utf8_lossy(&pending).into_owned();
                            pending.clear();
                            job.record_line(&controller, &line, progress_parser, base, span);
                        }
                    } else if pending.len() < 8192 {
                        pending.push(b);
                    }
                }
            }
            Err(_) => break,
        }
    }
    if !pending.is_empty() {
        let line = String::from_utf8_lossy(&pending).into_owned();
        job.record_line(&controller, &line, progress_parser, base, span);
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_child_with_progress(
    job: &Arc<ConvertJob>,
    controller: &Controller,
    exe: &Path,
    args: &[String],
    label: &str,
    progress_parser: Option<fn(&str) -> Option<f32>>,
    base: f32,
    span: f32,
    offline_hf_cache: Option<&Path>,
) -> Result<(), JobFailure> {
    if job.is_cancelled() {
        return Err(JobFailure::Cancelled);
    }

    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(cache_dir) = offline_hf_cache {
        let _ = tokio::fs::create_dir_all(cache_dir).await;
        cmd.env("HF_HOME", cache_dir).env("HF_HUB_OFFLINE", "1");
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| JobFailure::Failed(format!("Failed to start {label}: {e}")))?;

    let stdout_task = child.stdout.take().map(|out| {
        tokio::spawn(read_stream_chunks(
            out,
            Arc::clone(job),
            controller.clone(),
            progress_parser,
            base,
            span,
        ))
    });
    let stderr_task = child.stderr.take().map(|err| {
        tokio::spawn(read_stream_chunks(
            err,
            Arc::clone(job),
            controller.clone(),
            progress_parser,
            base,
            span,
        ))
    });

    let status = tokio::select! {
        res = child.wait() => res,
        () = job.cancel.notified() => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            if let Some(t) = stdout_task { t.abort(); }
            if let Some(t) = stderr_task { t.abort(); }
            return Err(JobFailure::Cancelled);
        }
    };

    if let Some(t) = stdout_task {
        let _ = t.await;
    }
    if let Some(t) = stderr_task {
        let _ = t.await;
    }

    if job.is_cancelled() {
        return Err(JobFailure::Cancelled);
    }

    let status = status.map_err(|e| JobFailure::Failed(format!("{label} wait failed: {e}")))?;
    if !status.success() {
        let tail = job
            .snapshot()
            .map(|s| {
                let len = s.logs.len();
                let start = len.saturating_sub(6);
                s.logs[start..].join(" | ")
            })
            .unwrap_or_default();
        return Err(JobFailure::Failed(if tail.is_empty() {
            format!("{label} exited with {status}")
        } else {
            format!("{label} exited with {status}: {tail}")
        }));
    }
    Ok(())
}

struct ImatrixStep<'a> {
    bin: &'a Path,
    input_gguf: &'a Path,
    scratch_dir: &'a Path,
    cfg: &'a ImatrixConfig,
    threads: Option<u32>,
    base: f32,
    span: f32,
}

async fn run_imatrix_step(
    job: &Arc<ConvertJob>,
    controller: &Controller,
    step: ImatrixStep<'_>,
) -> Result<PathBuf, JobFailure> {
    let ImatrixStep {
        bin: imatrix_bin,
        input_gguf,
        scratch_dir,
        cfg,
        threads,
        base,
        span,
    } = step;
    if job.is_cancelled() {
        return Err(JobFailure::Cancelled);
    }
    if server_busy(controller) {
        return Err(JobFailure::Failed(ConvertError::ServerBusy.to_string()));
    }
    // Free VRAM right before launching llama-imatrix (no requests are in flight).
    controller.unload_all().await;
    if job.is_cancelled() {
        return Err(JobFailure::Cancelled);
    }

    let calib_path = match &cfg.calibration_file {
        Some(existing) => existing.clone(),
        None => {
            let dest = scratch_dir.join("calibration.txt");
            let text = cfg
                .calibration_text
                .as_deref()
                .filter(|t| !t.trim().is_empty())
                .unwrap_or(DEFAULT_CALIBRATION_TEXT);
            tokio::fs::write(&dest, text.as_bytes())
                .await
                .map_err(|e| {
                    JobFailure::Failed(format!("Failed to write calibration file: {e}"))
                })?;
            dest
        }
    };

    let out_path = scratch_dir.join("imatrix.dat");
    let mut args = vec![
        "-m".to_string(),
        input_gguf.to_string_lossy().into_owned(),
        "-f".to_string(),
        calib_path.to_string_lossy().into_owned(),
        "-o".to_string(),
        out_path.to_string_lossy().into_owned(),
    ];
    if let Some(ctx) = cfg.ctx_size
        && ctx > 0
    {
        args.push("-c".to_string());
        args.push(ctx.to_string());
    }
    if let Some(chunks) = cfg.chunks
        && chunks > 0
    {
        args.push("--chunks".to_string());
        args.push(chunks.to_string());
    }
    if let Some(t) = threads
        && t > 0
    {
        args.push("-t".to_string());
        args.push(t.to_string());
    }

    job.set_phase(
        controller,
        ConvertPhase::Imatrix,
        base,
        "Computing importance matrix…",
    );
    run_child_with_progress(
        job,
        controller,
        imatrix_bin,
        &args,
        "llama-imatrix",
        Some(parse_imatrix_progress),
        base,
        span,
        None,
    )
    .await?;
    Ok(out_path)
}

async fn download_hf_source(
    job: &Arc<ConvertJob>,
    controller: &Controller,
    info: &HfSafetensorsRepoInfo,
    dest_dir: &Path,
    base: f32,
    span: f32,
) -> Result<PathBuf, JobFailure> {
    job.set_phase(
        controller,
        ConvertPhase::Downloading,
        base,
        format!("Downloading {}…", info.repo_id),
    );
    let hf = controller.hf_client();
    let job_cb = Arc::clone(job);
    let ctrl_cb = controller.clone();
    hf.download_safetensors_repo(info, dest_dir, &job.cancelled, |done, total, file| {
        let frac = if total > 0 {
            (done as f64 / total as f64).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let label = format!("Downloading {file}…");
        job_cb.set_progress(&ctrl_cb, base + frac * span, Some(label));
    })
    .await
    .map_err(|err| match err {
        HfError::Cancelled => JobFailure::Cancelled,
        other => JobFailure::Failed(format!("Download failed: {other}")),
    })
}

async fn verify_gguf_file(path: &Path) -> Result<u64, JobFailure> {
    let path_owned = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        parse_gguf_file(&path_owned)
            .map_err(|e| JobFailure::Failed(format!("GGUF verification failed: {e}")))?;
        let meta = std::fs::metadata(&path_owned)
            .map_err(|e| JobFailure::Failed(format!("Failed to stat output file: {e}")))?;
        Ok(meta.len())
    })
    .await
    .map_err(|e| JobFailure::Failed(e.to_string()))?
}

struct JobTools {
    llama_quantize: Option<PathBuf>,
    llama_imatrix: Option<PathBuf>,
    gguf_python: Option<PathBuf>,
    gguf_script: Option<PathBuf>,
    mlx_python: Option<PathBuf>,
}

struct JobPlan {
    req: ConvertRequest,
    plan: QuantPlanEstimate,
    resolved: ResolvedSource,
    tools: JobTools,
    models_dir: PathBuf,
    safe_name: String,
    final_output: PathBuf,
}

async fn run_job(job: Arc<ConvertJob>, controller: Controller, jp: JobPlan) {
    let _running_guard = RunningGuard(&job.running);
    let job_id = job.snapshot().map(|s| s.id).unwrap_or_else(Uuid::new_v4);
    let scratch_dir = jp.models_dir.join(format!(".enif-convert-{job_id}"));
    // Keep temp output inside the job's own scratch directory (same filesystem as models_dir)
    // so atomic rename works and exiting jobs can never clobber another job's temp file.
    let tmp_output = if jp.req.kind == ConversionKind::SafetensorsToMlx {
        scratch_dir.join("mlx_out")
    } else {
        scratch_dir.join(format!("{}.gguf.tmp", jp.safe_name))
    };

    let result = execute_job(&job, &controller, &jp, &scratch_dir, &tmp_output).await;

    // Always clean up scratch directory and any unpromoted temp output file.
    let _ = tokio::fs::remove_dir_all(&scratch_dir).await;

    match result {
        Ok(output_bytes) => {
            job.finish_ok(&controller, jp.final_output.clone(), output_bytes);
            controller.rescan_models().await;
        }
        Err(JobFailure::Cancelled) => {
            job.finish_cancelled(&controller);
        }
        Err(JobFailure::Failed(err)) => {
            job.finish_failed(&controller, err);
        }
    }
}

async fn execute_job(
    job: &Arc<ConvertJob>,
    controller: &Controller,
    jp: &JobPlan,
    scratch_dir: &Path,
    tmp_output: &Path,
) -> Result<u64, JobFailure> {
    tokio::fs::create_dir_all(scratch_dir)
        .await
        .map_err(|e| JobFailure::Failed(format!("Failed to create scratch directory: {e}")))?;

    match jp.req.kind {
        ConversionKind::QuantizeGguf => {
            let ResolvedSource::LocalModel(ref model) = jp.resolved else {
                return Err(JobFailure::Failed("Missing local model".to_string()));
            };
            let quantize_bin =
                jp.tools.llama_quantize.as_deref().ok_or_else(|| {
                    JobFailure::Failed("llama-quantize not installed".to_string())
                })?;

            let (im_path, q_base, q_span) = if jp.req.imatrix.enabled {
                let im_bin =
                    jp.tools.llama_imatrix.as_deref().ok_or_else(|| {
                        JobFailure::Failed("llama-imatrix not installed".to_string())
                    })?;
                let im = run_imatrix_step(
                    job,
                    controller,
                    ImatrixStep {
                        bin: im_bin,
                        input_gguf: &model.path,
                        scratch_dir,
                        cfg: &jp.req.imatrix,
                        threads: jp.req.threads,
                        base: 0.05,
                        span: 0.35,
                    },
                )
                .await?;
                (Some(im), 0.40, 0.50)
            } else {
                (None, 0.05, 0.85)
            };

            job.set_phase(
                controller,
                ConvertPhase::Quantizing,
                q_base,
                format!("Quantizing to {}…", jp.plan.recommended_quant),
            );
            let args = build_llama_quantize_args(
                &model.path,
                tmp_output,
                &jp.plan.recommended_quant,
                &jp.plan.tensor_type_rules,
                im_path.as_deref(),
                jp.req.allow_requantize,
                jp.req.threads,
            );
            run_child_with_progress(
                job,
                controller,
                quantize_bin,
                &args,
                "llama-quantize",
                Some(parse_quantize_progress),
                q_base,
                q_span,
                None,
            )
            .await?;

            job.set_phase(
                controller,
                ConvertPhase::Verifying,
                0.92,
                "Verifying GGUF output…",
            );
            let output_bytes = verify_gguf_file(tmp_output).await?;
            if job.is_cancelled() {
                return Err(JobFailure::Cancelled);
            }
            tokio::fs::rename(tmp_output, &jp.final_output)
                .await
                .map_err(|e| JobFailure::Failed(format!("Failed to finalize output file: {e}")))?;

            // Delete source shards ONLY after verified atomic promotion succeeded.
            if jp.req.delete_source && !job.is_cancelled() {
                for shard in &model.shard_paths {
                    if shard != &jp.final_output
                        && let Err(err) = tokio::fs::remove_file(shard).await
                    {
                        tracing::warn!(
                            "Failed to delete source shard '{}': {err}",
                            shard.display()
                        );
                    }
                }
            }

            Ok(output_bytes)
        }
        ConversionKind::SafetensorsToGguf => {
            let python =
                jp.tools.gguf_python.as_deref().ok_or_else(|| {
                    JobFailure::Failed("GGUF converter Python missing".to_string())
                })?;
            let script =
                jp.tools.gguf_script.as_deref().ok_or_else(|| {
                    JobFailure::Failed("convert_hf_to_gguf.py missing".to_string())
                })?;

            let (src_dir, is_hf) = match &jp.resolved {
                ResolvedSource::HuggingFace(info) => {
                    let dl_dir = scratch_dir.join("src");
                    let span = if jp.req.quantize_after { 0.30 } else { 0.45 };
                    let path =
                        download_hf_source(job, controller, info, &dl_dir, 0.02, span).await?;
                    (path, true)
                }
                ResolvedSource::LocalDir { path } => (path.clone(), false),
                ResolvedSource::LocalModel(_) => {
                    return Err(JobFailure::Failed("Invalid source type".to_string()));
                }
            };

            let conv_base = if is_hf {
                if jp.req.quantize_after { 0.32 } else { 0.47 }
            } else {
                0.05
            };
            let conv_span = if jp.req.quantize_after {
                if is_hf { 0.23 } else { 0.35 }
            } else if is_hf {
                0.43
            } else {
                0.85
            };

            let intermediate = scratch_dir.join("intermediate.gguf");
            job.set_phase(
                controller,
                ConvertPhase::Converting,
                conv_base,
                format!(
                    "Converting Safetensors to {} GGUF…",
                    jp.req.out_type.cli_value()
                ),
            );
            let conv_args = vec![
                script.to_string_lossy().into_owned(),
                src_dir.to_string_lossy().into_owned(),
                "--outfile".to_string(),
                intermediate.to_string_lossy().into_owned(),
                "--outtype".to_string(),
                jp.req.out_type.cli_value().to_string(),
            ];
            let hf_cache = scratch_dir.join("hf-cache");
            run_child_with_progress(
                job,
                controller,
                python,
                &conv_args,
                "convert_hf_to_gguf.py",
                Some(parse_convert_progress),
                conv_base,
                conv_span,
                Some(&hf_cache),
            )
            .await?;

            let output_bytes = if jp.req.quantize_after {
                let quantize_bin = jp.tools.llama_quantize.as_deref().ok_or_else(|| {
                    JobFailure::Failed("llama-quantize not installed".to_string())
                })?;
                let after_conv = conv_base + conv_span;
                let (im_path, q_base, q_span) = if jp.req.imatrix.enabled {
                    let im_bin = jp.tools.llama_imatrix.as_deref().ok_or_else(|| {
                        JobFailure::Failed("llama-imatrix not installed".to_string())
                    })?;
                    let im_span = (0.90 - after_conv) * 0.4;
                    let im = run_imatrix_step(
                        job,
                        controller,
                        ImatrixStep {
                            bin: im_bin,
                            input_gguf: &intermediate,
                            scratch_dir,
                            cfg: &jp.req.imatrix,
                            threads: jp.req.threads,
                            base: after_conv,
                            span: im_span,
                        },
                    )
                    .await?;
                    (
                        Some(im),
                        after_conv + im_span,
                        0.90 - (after_conv + im_span),
                    )
                } else {
                    (None, after_conv, 0.90 - after_conv)
                };

                job.set_phase(
                    controller,
                    ConvertPhase::Quantizing,
                    q_base,
                    format!("Quantizing to {}…", jp.plan.recommended_quant),
                );
                let q_args = build_llama_quantize_args(
                    &intermediate,
                    tmp_output,
                    &jp.plan.recommended_quant,
                    &jp.plan.tensor_type_rules,
                    im_path.as_deref(),
                    jp.req.allow_requantize,
                    jp.req.threads,
                );
                run_child_with_progress(
                    job,
                    controller,
                    quantize_bin,
                    &q_args,
                    "llama-quantize",
                    Some(parse_quantize_progress),
                    q_base,
                    q_span,
                    None,
                )
                .await?;

                job.set_phase(
                    controller,
                    ConvertPhase::Verifying,
                    0.92,
                    "Verifying GGUF output…",
                );
                let bytes = verify_gguf_file(tmp_output).await?;
                if job.is_cancelled() {
                    return Err(JobFailure::Cancelled);
                }
                tokio::fs::rename(tmp_output, &jp.final_output)
                    .await
                    .map_err(|e| {
                        JobFailure::Failed(format!("Failed to finalize output file: {e}"))
                    })?;

                if jp.req.keep_intermediate && !job.is_cancelled() {
                    let kept = jp.models_dir.join(format!(
                        "{}-{}.gguf",
                        jp.safe_name,
                        jp.req.out_type.cli_value()
                    ));
                    if kept != jp.final_output
                        && !kept.exists()
                        && let Err(err) = tokio::fs::rename(&intermediate, &kept).await
                    {
                        tracing::warn!("Failed to keep intermediate GGUF: {err}");
                    }
                }
                bytes
            } else {
                job.set_phase(
                    controller,
                    ConvertPhase::Verifying,
                    0.92,
                    "Verifying GGUF output…",
                );
                let bytes = verify_gguf_file(&intermediate).await?;
                if job.is_cancelled() {
                    return Err(JobFailure::Cancelled);
                }
                tokio::fs::rename(&intermediate, &jp.final_output)
                    .await
                    .map_err(|e| {
                        JobFailure::Failed(format!("Failed to finalize output file: {e}"))
                    })?;
                bytes
            };

            if is_hf && jp.req.keep_source_download {
                let keep_root = jp.models_dir.join("hf-sources");
                let keep_dest = keep_root.join(&jp.safe_name);
                if tokio::fs::create_dir_all(&keep_root).await.is_ok()
                    && !keep_dest.exists()
                    && let Err(err) = tokio::fs::rename(&src_dir, &keep_dest).await
                {
                    tracing::warn!("Failed to keep downloaded source: {err}");
                }
            }

            Ok(output_bytes)
        }
        ConversionKind::SafetensorsToMlx => {
            let python =
                jp.tools.mlx_python.as_deref().ok_or_else(|| {
                    JobFailure::Failed("MLX converter Python missing".to_string())
                })?;

            let (src_dir, is_hf) = match &jp.resolved {
                ResolvedSource::HuggingFace(info) => {
                    let dl_dir = scratch_dir.join("src");
                    let path =
                        download_hf_source(job, controller, info, &dl_dir, 0.02, 0.43).await?;
                    (path, true)
                }
                ResolvedSource::LocalDir { path } => (path.clone(), false),
                ResolvedSource::LocalModel(_) => {
                    return Err(JobFailure::Failed("Invalid source type".to_string()));
                }
            };

            if server_busy(controller) {
                return Err(JobFailure::Failed(ConvertError::ServerBusy.to_string()));
            }

            let conv_base = if is_hf { 0.45 } else { 0.05 };
            let conv_span = 0.90 - conv_base;
            let step_msg = if jp.req.mlx.quantize {
                format!("Converting Safetensors to {}-bit MLX…", jp.req.mlx.bits)
            } else {
                format!(
                    "Converting Safetensors to {} MLX…",
                    jp.req
                        .mlx
                        .dtype
                        .as_deref()
                        .filter(|d| !d.trim().is_empty())
                        .unwrap_or("unquantized")
                )
            };
            job.set_phase(controller, ConvertPhase::Converting, conv_base, step_msg);
            let args = build_mlx_convert_args(&src_dir, tmp_output, &jp.req.mlx);

            let hf_cache = scratch_dir.join("hf-cache");
            run_child_with_progress(
                job,
                controller,
                python,
                &args,
                "mlx_lm.convert",
                Some(parse_convert_progress),
                conv_base,
                conv_span,
                Some(&hf_cache),
            )
            .await?;

            job.set_phase(
                controller,
                ConvertPhase::Verifying,
                0.92,
                "Verifying MLX output…",
            );
            let tmp_owned = tmp_output.to_path_buf();
            let output_bytes = tokio::task::spawn_blocking(move || verify_mlx_output(&tmp_owned))
                .await
                .map_err(|e| JobFailure::Failed(e.to_string()))??;

            if let Some(parent) = jp.final_output.parent() {
                tokio::fs::create_dir_all(parent).await.map_err(|e| {
                    JobFailure::Failed(format!("Failed to create MLX output directory: {e}"))
                })?;
            }
            if job.is_cancelled() {
                return Err(JobFailure::Cancelled);
            }
            if jp.final_output.exists() {
                return Err(JobFailure::Failed(format!(
                    "MLX output directory already exists: {}",
                    jp.final_output.display()
                )));
            }
            tokio::fs::rename(tmp_output, &jp.final_output)
                .await
                .map_err(|e| {
                    JobFailure::Failed(format!("Failed to finalize MLX output directory: {e}"))
                })?;

            if is_hf && jp.req.keep_source_download {
                let keep_root = jp.models_dir.join("hf-sources");
                let keep_dest = keep_root.join(&jp.safe_name);
                if tokio::fs::create_dir_all(&keep_root).await.is_ok()
                    && !keep_dest.exists()
                    && let Err(err) = tokio::fs::rename(&src_dir, &keep_dest).await
                {
                    tracing::warn!("Failed to keep downloaded source: {err}");
                }
            }

            Ok(output_bytes)
        }
    }
}

/// Manages a single active conversion/quantization job and pre-flight planning.
#[derive(Default)]
pub struct Converter {
    job: Mutex<Option<Arc<ConvertJob>>>,
}

impl Converter {
    pub fn status(&self) -> Option<ConvertJobStatus> {
        self.job
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .and_then(|j| j.snapshot())
    }

    fn is_running(&self) -> bool {
        self.job
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .is_some_and(|j| j.running.load(Ordering::SeqCst))
    }

    pub fn cancel(&self, controller: &Controller) {
        let Some(job) = self.job.lock().ok().and_then(|g| g.clone()) else {
            return;
        };
        if !job.running.load(Ordering::SeqCst) {
            return;
        }
        job.cancelled.store(true, Ordering::SeqCst);
        job.cancel.notify_waiters();
        let snap = {
            let Ok(mut s) = job.status.lock() else {
                return;
            };
            if s.phase.is_terminal() {
                return;
            }
            s.step_label = "Cancelling…".to_string();
            s.clone()
        };
        job.maybe_emit(controller, snap, true);
    }

    pub async fn plan(
        &self,
        controller: &Controller,
        req: &ConvertRequest,
    ) -> Result<QuantPlanEstimate, ConvertError> {
        let (plan, _) = resolve_plan_internal(controller, req).await?;
        Ok(plan)
    }

    pub async fn start(
        &self,
        controller: Controller,
        req: ConvertRequest,
    ) -> Result<ConvertJobStatus, ConvertError> {
        if self.is_running() {
            return Err(ConvertError::AlreadyRunning);
        }

        // Check platform and tool availability upfront before doing network planning.
        let cfg = controller.config().await;
        let hw = controller.state().hardware.read().await.clone();
        let discovered = discover_converter_tools(&cfg, &hw);

        let tools = match req.kind {
            ConversionKind::QuantizeGguf => {
                if discovered.llama_quantize.is_none() {
                    return Err(ConvertError::ToolMissing(
                        "llama-quantize is not installed; install the llama.cpp runtime first"
                            .to_string(),
                    ));
                }
                if req.imatrix.enabled && discovered.llama_imatrix.is_none() {
                    return Err(ConvertError::ToolMissing(
                        "llama-imatrix is not installed; install a llama.cpp runtime that includes llama-imatrix"
                            .to_string(),
                    ));
                }
                JobTools {
                    llama_quantize: discovered.llama_quantize,
                    llama_imatrix: discovered.llama_imatrix,
                    gguf_python: None,
                    gguf_script: None,
                    mlx_python: None,
                }
            }
            ConversionKind::SafetensorsToGguf => {
                if !discovered.gguf_converter.installed {
                    return Err(ConvertError::ToolMissing(
                        "GGUF converter environment is not installed".to_string(),
                    ));
                }
                if req.quantize_after && discovered.llama_quantize.is_none() {
                    return Err(ConvertError::ToolMissing(
                        "llama-quantize is not installed; install the llama.cpp runtime first"
                            .to_string(),
                    ));
                }
                if req.quantize_after && req.imatrix.enabled && discovered.llama_imatrix.is_none() {
                    return Err(ConvertError::ToolMissing(
                        "llama-imatrix is not installed".to_string(),
                    ));
                }
                JobTools {
                    llama_quantize: discovered.llama_quantize,
                    llama_imatrix: discovered.llama_imatrix,
                    gguf_python: discovered.gguf_converter.python_path,
                    gguf_script: discovered.gguf_converter.script_path,
                    mlx_python: None,
                }
            }
            ConversionKind::SafetensorsToMlx => {
                if !enif_runtime::is_mlx_supported() {
                    return Err(ConvertError::Unsupported(
                        "MLX conversion requires Apple Silicon macOS".to_string(),
                    ));
                }
                if !discovered.mlx_converter.installed {
                    return Err(ConvertError::ToolMissing(
                        "MLX converter environment is not installed".to_string(),
                    ));
                }
                JobTools {
                    llama_quantize: None,
                    llama_imatrix: None,
                    gguf_python: None,
                    gguf_script: None,
                    mlx_python: discovered.mlx_converter.python_path,
                }
            }
        };

        let (plan, resolved) = resolve_plan_internal(&controller, &req).await?;

        if !plan.disk_space_ok {
            return Err(ConvertError::InsufficientDiskSpace {
                needed: plan.estimated_peak_scratch_bytes,
                available: plan.available_disk_bytes.unwrap_or(0),
            });
        }

        if req.kind == ConversionKind::QuantizeGguf && plan.source_is_lossy && !req.allow_requantize
        {
            return Err(ConvertError::BadRequest(
                "Source model is already lossy-quantized. Enable allow_requantize to continue."
                    .to_string(),
            ));
        }

        let needs_gpu_guard = (req.kind == ConversionKind::SafetensorsToMlx)
            || (req.imatrix.enabled
                && (req.kind == ConversionKind::QuantizeGguf || req.quantize_after));
        if needs_gpu_guard && server_busy(&controller) {
            return Err(ConvertError::ServerBusy);
        }

        let safe_name = match &req.output_name {
            Some(raw) => {
                let base = if req.kind == ConversionKind::SafetensorsToMlx {
                    raw.trim()
                } else {
                    strip_gguf_suffix(raw)
                };
                sanitize_output_name(base)?
            }
            None => default_output_base(&req, &resolved, &plan.recommended_quant),
        };

        let final_output = if req.kind == ConversionKind::SafetensorsToMlx {
            cfg.models_dir.join("mlx").join(&safe_name)
        } else {
            cfg.models_dir.join(format!("{safe_name}.gguf"))
        };

        if let ResolvedSource::LocalModel(ref model) = resolved
            && model.shard_paths.iter().any(|s| s == &final_output)
        {
            return Err(ConvertError::BadRequest(
                "Output name matches the source model file; choose a different output name"
                    .to_string(),
            ));
        }
        if final_output.exists() {
            return Err(ConvertError::BadRequest(format!(
                "Output already exists: {}",
                final_output.display()
            )));
        }

        let source_label = source_label_for(&resolved);
        let target_label = if req.kind == ConversionKind::SafetensorsToMlx {
            if req.mlx.quantize {
                format!("MLX {}-bit", req.mlx.bits)
            } else {
                format!(
                    "MLX {}",
                    req.mlx
                        .dtype
                        .as_deref()
                        .filter(|d| !d.trim().is_empty())
                        .unwrap_or("unquantized")
                )
            }
        } else {
            plan.recommended_quant.clone()
        };

        let status = ConvertJobStatus {
            id: Uuid::new_v4(),
            kind: req.kind,
            source_label,
            target_label,
            phase: ConvertPhase::Queued,
            progress: 0.0,
            step_label: "Queued".to_string(),
            output_path: None,
            output_bytes: None,
            started_at: Utc::now(),
            finished_at: None,
            error: None,
            logs: Vec::new(),
        };

        let job = Arc::new(ConvertJob {
            status: Mutex::new(status.clone()),
            last_emit: Mutex::new(None),
            cancelled: AtomicBool::new(false),
            running: AtomicBool::new(true),
            cancel: Notify::new(),
        });

        // Atomically check-and-register the active job slot.
        {
            let mut slot = self
                .job
                .lock()
                .map_err(|_| ConvertError::Internal("Converter lock poisoned".to_string()))?;
            if let Some(existing) = slot.as_ref()
                && existing.running.load(Ordering::SeqCst)
            {
                return Err(ConvertError::AlreadyRunning);
            }
            *slot = Some(Arc::clone(&job));
        }

        job.maybe_emit(&controller, status.clone(), true);

        let jp = JobPlan {
            req,
            plan,
            resolved,
            tools,
            models_dir: cfg.models_dir,
            safe_name,
            final_output,
        };
        tokio::spawn(async move {
            run_job(job, controller, jp).await;
        });

        Ok(status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_output_name_accepts_safe_and_rejects_traversal() {
        assert_eq!(
            sanitize_output_name("my-model_v1.2").unwrap(),
            "my-model_v1.2"
        );
        assert_eq!(
            sanitize_output_name("  Llama-Q4_K_M  ").unwrap(),
            "Llama-Q4_K_M"
        );

        assert!(sanitize_output_name("").is_err());
        assert!(sanitize_output_name("   ").is_err());
        assert!(sanitize_output_name(".").is_err());
        assert!(sanitize_output_name("..").is_err());
        assert!(sanitize_output_name(".hidden").is_err());
        assert!(sanitize_output_name("foo..bar").is_err());
        assert!(sanitize_output_name("sub/model").is_err());
        assert!(sanitize_output_name("sub\\model").is_err());
        assert!(sanitize_output_name("C:model").is_err());
        assert!(sanitize_output_name("bad\0name").is_err());
        assert!(sanitize_output_name("bad name").is_err());
        assert!(sanitize_output_name("model.").is_err());
        assert!(sanitize_output_name("CON").is_err());
        assert!(sanitize_output_name("nul.gguf").is_err());
        assert!(sanitize_output_name("COM1").is_err());
        assert!(sanitize_output_name(&"a".repeat(121)).is_err());
        assert_eq!(strip_gguf_suffix("model.GGUF"), "model");
        assert_eq!(strip_gguf_suffix("model.gguf"), "model");
        assert_eq!(strip_gguf_suffix("model"), "model");
    }

    #[test]
    fn progress_parsers_handle_expected_formats() {
        assert!(
            (parse_quantize_progress("[  42/ 291] blk.0.attn_q.weight").unwrap() - 42.0 / 291.0)
                .abs()
                < 1e-5
        );
        assert!((parse_quantize_progress("[291/291]").unwrap() - 1.0).abs() < 1e-5);
        assert!(parse_quantize_progress("[10/0]").is_none());
        assert!(parse_quantize_progress("[15/10]").is_none());
        assert!(parse_quantize_progress("no progress here").is_none());

        assert!(
            (parse_imatrix_progress("compute_imatrix: [12/64]").unwrap() - 12.0 / 64.0).abs()
                < 1e-5
        );
        assert!((parse_imatrix_progress("chunk 16/64 done").unwrap() - 0.25).abs() < 1e-5);
        assert!(parse_imatrix_progress("chunk 0/0").is_none());

        assert!((parse_convert_progress("Writing:  45%|████▌     |").unwrap() - 0.45).abs() < 1e-5);
        assert!((parse_convert_progress("progress 99.5%").unwrap() - 0.995).abs() < 1e-5);
        assert!((parse_convert_progress("[ 10/ 40] tensor").unwrap() - 0.25).abs() < 1e-5);
        assert!(parse_convert_progress("150%").is_none());
    }

    #[test]
    fn build_llama_quantize_args_orders_flags_before_positionals() {
        let rules = vec![
            TensorTypeOverride {
                pattern: r"token_embd\.weight".into(),
                quant_type: "q6_k".into(),
            },
            TensorTypeOverride {
                pattern: r"ffn_.*_exps\.weight".into(),
                quant_type: "iq4_xs".into(),
            },
        ];
        let args = build_llama_quantize_args(
            Path::new("in.gguf"),
            Path::new("out.gguf.tmp"),
            "Q4_K_M",
            &rules,
            Some(Path::new("imatrix.dat")),
            true,
            Some(8),
        );
        assert_eq!(
            args,
            vec![
                "--allow-requantize",
                "--imatrix",
                "imatrix.dat",
                "--tensor-type",
                r"token_embd\.weight=q6_k",
                "--tensor-type",
                r"ffn_.*_exps\.weight=iq4_xs",
                "in.gguf",
                "out.gguf.tmp",
                "Q4_K_M",
                "8",
            ]
        );

        let minimal = build_llama_quantize_args(
            Path::new("a.gguf"),
            Path::new("b.gguf"),
            "Q8_0",
            &[],
            None,
            false,
            Some(0),
        );
        assert_eq!(minimal, vec!["a.gguf", "b.gguf", "Q8_0"]);
    }

    #[test]
    fn default_calibration_text_is_substantial() {
        assert!(DEFAULT_CALIBRATION_TEXT.len() >= 3000);
        assert!(DEFAULT_CALIBRATION_TEXT.contains("RMSNorm"));
        assert!(DEFAULT_CALIBRATION_TEXT.contains("quantisiert"));
    }

    #[test]
    fn log_ring_buffer_caps_at_100_lines() {
        let mut status = ConvertJobStatus {
            id: Uuid::new_v4(),
            kind: ConversionKind::QuantizeGguf,
            source_label: "src".into(),
            target_label: "Q4_K_M".into(),
            phase: ConvertPhase::Quantizing,
            progress: 0.0,
            step_label: "test".into(),
            output_path: None,
            output_bytes: None,
            started_at: Utc::now(),
            finished_at: None,
            error: None,
            logs: Vec::new(),
        };
        for i in 0..135 {
            ConvertJob::push_log_inner(&mut status, &format!("line {i}"));
        }
        assert_eq!(status.logs.len(), MAX_LOG_LINES);
        assert_eq!(status.logs.first().unwrap(), "line 35");
        assert_eq!(status.logs.last().unwrap(), "line 134");
    }

    #[test]
    fn mlx_convert_args_honor_quantize_and_extra_flags() {
        let unquant = MlxQuantConfig {
            quantize: false,
            bits: 4,
            group_size: 64,
            dtype: Some("bfloat16".into()),
            q_mode: Some("mxfp4".into()),
            quant_predicate: Some("mixed_4_6".into()),
            trust_remote_code: true,
        };
        let args = build_mlx_convert_args(Path::new("src"), Path::new("dst"), &unquant);
        assert_eq!(
            args,
            vec![
                "-m",
                "mlx_lm.convert",
                "--hf-path",
                "src",
                "--mlx-path",
                "dst",
                "--dtype",
                "bfloat16",
                "--trust-remote-code",
            ]
        );
        assert!(!args.contains(&"-q".to_string()));
        assert!(!args.contains(&"--q-bits".to_string()));
        assert!(!args.contains(&"--q-group-size".to_string()));
        assert!(!args.contains(&"--q-mode".to_string()));
        assert!(!args.contains(&"--quant-predicate".to_string()));

        let quant = MlxQuantConfig {
            quantize: true,
            bits: 4,
            group_size: 128,
            dtype: Some("float16".into()),
            q_mode: Some("MXFP4".into()),
            quant_predicate: Some("MIXED_3_6".into()),
            trust_remote_code: false,
        };
        let q_args = build_mlx_convert_args(Path::new("src"), Path::new("dst"), &quant);
        assert_eq!(
            q_args,
            vec![
                "-m",
                "mlx_lm.convert",
                "--hf-path",
                "src",
                "--mlx-path",
                "dst",
                "-q",
                "--q-bits",
                "4",
                "--q-group-size",
                "128",
                "--q-mode",
                "mxfp4",
                "--quant-predicate",
                "mixed_3_6",
                "--dtype",
                "float16",
            ]
        );
    }

    #[test]
    fn mlx_preflight_fit_never_reports_partial_offload() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let preset = enif_core::LoadPreset {
            context_length: 8192,
            ..Default::default()
        };
        assert_eq!(estimate_mlx_fit(5 * GIB, &preset, 0), VramFitLevel::Unknown);
        assert_eq!(
            estimate_mlx_fit(5 * GIB, &preset, 16 * GIB),
            VramFitLevel::FullGpu
        );
        assert_eq!(
            estimate_mlx_fit(18 * GIB, &preset, 16 * GIB),
            VramFitLevel::TooLarge
        );
    }
}
