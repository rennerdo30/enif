//! Persistent usage statistics for `/v1` requests.
//!
//! Every finished request is folded into an hourly aggregate keyed by model, client, route
//! (this server, a cluster node or an external provider), routing preset, endpoint and status.
//! Latencies are kept as fixed histograms so percentiles survive aggregation. Aggregates are
//! written to one JSON file per UTC day below `<data dir>/usage` and pruned after the retention
//! period; recent failures are kept in memory for the failure list.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Duration as ChronoDuration, NaiveDate, TimeZone, Utc};
use enif_hw::{GpuInfo, HardwareSnapshot};
use serde::{Deserialize, Serialize};

use crate::gateway::RequestLogEntry;

/// Upper bounds (ms) of the latency histogram buckets; the last bucket is open-ended.
const LATENCY_BOUNDS_MS: [u64; 23] = [
    10, 25, 50, 100, 200, 350, 500, 750, 1_000, 1_500, 2_000, 3_000, 5_000, 7_500, 10_000, 15_000,
    20_000, 30_000, 45_000, 60_000, 120_000, 300_000, 600_000,
];
const BUCKETS: usize = LATENCY_BOUNDS_MS.len() + 1;
const SECONDS_PER_MINUTE: i64 = 60;
const SECONDS_PER_HOUR: i64 = 3_600;
const HOURS_PER_DAY: i64 = 24;
const RECENT_GPU_MINUTES: i64 = 60;
const MAX_FAILURES: usize = 200;
const FAILURES_IN_REPORT: usize = 50;
const TOP_ENTRIES: usize = 25;
const DEFAULT_RETENTION_DAYS: i64 = 90;
const PERCENT: f64 = 100.0;
const LOCAL_ROUTE: &str = "local";
const ANONYMOUS: &str = "anonymous";
const FILE_EXTENSION: &str = "json";
const GPU_FILE_PREFIX: &str = "gpu-";

/// Time window of a statistics report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum StatsRange {
    #[serde(rename = "24h")]
    Day,
    #[serde(rename = "7d")]
    Week,
    #[serde(rename = "30d")]
    Month,
    #[serde(rename = "90d")]
    Quarter,
}

impl StatsRange {
    fn hours(self) -> i64 {
        match self {
            Self::Day => HOURS_PER_DAY,
            Self::Week => 7 * HOURS_PER_DAY,
            Self::Month => 30 * HOURS_PER_DAY,
            Self::Quarter => 90 * HOURS_PER_DAY,
        }
    }

    /// Hours per chart point.
    fn step_hours(self) -> i64 {
        match self {
            Self::Day => 1,
            Self::Week => 6,
            Self::Month | Self::Quarter => HOURS_PER_DAY,
        }
    }
}

/// Dimensions one aggregate is kept for.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct UsageKey {
    model: String,
    client: String,
    route: String,
    #[serde(default)]
    preset: Option<String>,
    endpoint: String,
    status: u16,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Histogram(Vec<u32>);

impl Histogram {
    fn add(&mut self, ms: u64) {
        if self.0.len() != BUCKETS {
            self.0.resize(BUCKETS, 0);
        }
        let idx = LATENCY_BOUNDS_MS
            .iter()
            .position(|b| ms <= *b)
            .unwrap_or(BUCKETS - 1);
        self.0[idx] = self.0[idx].saturating_add(1);
    }

    fn merge(&mut self, other: &Self) {
        if other.0.is_empty() {
            return;
        }
        if self.0.len() != BUCKETS {
            self.0.resize(BUCKETS, 0);
        }
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a = a.saturating_add(*b);
        }
    }

    fn count(&self) -> u64 {
        self.0.iter().map(|c| u64::from(*c)).sum()
    }

    /// Approximate percentile (0–100) by linear interpolation inside the bucket.
    fn percentile(&self, pct: f64) -> Option<u64> {
        let total = self.count();
        if total == 0 {
            return None;
        }
        let target = (pct / PERCENT * total as f64).max(1.0);
        let mut seen = 0.0;
        for (idx, count) in self.0.iter().enumerate() {
            let count = f64::from(*count);
            if count == 0.0 {
                continue;
            }
            if seen + count >= target {
                let lower = if idx == 0 {
                    0
                } else {
                    LATENCY_BOUNDS_MS[idx - 1]
                };
                let upper = LATENCY_BOUNDS_MS
                    .get(idx)
                    .copied()
                    .unwrap_or(lower.saturating_mul(2));
                let fraction = (target - seen) / count;
                return Some(lower + ((upper - lower) as f64 * fraction).round() as u64);
            }
            seen += count;
        }
        LATENCY_BOUNDS_MS.last().copied()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Aggregate {
    #[serde(default)]
    images: u64,
    #[serde(default)]
    audio_seconds: f64,
    #[serde(default)]
    audio_elapsed_ms: u64,
    #[serde(default)]
    fallbacks: u64,
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    #[serde(default)]
    cost_usd: f64,
    duration: Histogram,
    ttft: Histogram,
    #[serde(default)]
    queue_ms_sum: u64,
    #[serde(default)]
    queued: u64,
    #[serde(default)]
    tps_sum: f64,
    #[serde(default)]
    tps_count: u64,
    /// Prompt tokens served from a cache (llama.cpp KV cache reuse or provider prompt caching).
    #[serde(default)]
    cached_tokens: u64,
    /// Prompt tokens written to a provider prompt cache.
    #[serde(default)]
    cache_write_tokens: u64,
    /// Prompt tokens of requests that reported cache information (denominator of the hit rate).
    #[serde(default)]
    cache_reported_prompt_tokens: u64,
    #[serde(default)]
    prefill_tps_sum: f64,
    #[serde(default)]
    prefill_tps_count: u64,
}

impl Aggregate {
    fn add(&mut self, e: &RequestLogEntry) {
        self.requests += 1;
        self.images += e.images;
        self.fallbacks += e.previous_targets.len() as u64;
        if let Some(seconds) = e.audio_seconds.filter(|s| *s > 0. && s.is_finite()) {
            self.audio_seconds += seconds;
            self.audio_elapsed_ms += e.duration_ms;
        }
        if e.status >= 400 || e.error.is_some() {
            self.errors += 1;
        }
        self.prompt_tokens += e.prompt_tokens.unwrap_or(0);
        self.completion_tokens += e.completion_tokens.unwrap_or(0);
        self.cost_usd += e.cost_usd.unwrap_or(0.0);
        self.duration.add(e.duration_ms);
        if let Some(t) = e.ttft_ms {
            self.ttft.add(t);
        }
        if let Some(q) = e.queue_ms.filter(|q| *q > 0) {
            self.queue_ms_sum += q;
            self.queued += 1;
        }
        if let Some(tps) = e.tokens_per_sec.filter(|t| t.is_finite() && *t > 0.0) {
            self.tps_sum += tps;
            self.tps_count += 1;
        }
        if let Some(cached) = e.cached_tokens {
            self.cached_tokens += cached;
            self.cache_reported_prompt_tokens += e.prompt_tokens.unwrap_or(0).max(cached);
        }
        self.cache_write_tokens += e.cache_write_tokens.unwrap_or(0);
        if let Some(tps) = e.prefill_tps.filter(|t| t.is_finite() && *t > 0.0) {
            self.prefill_tps_sum += tps;
            self.prefill_tps_count += 1;
        }
    }

    fn merge(&mut self, o: &Self) {
        self.requests += o.requests;
        self.images += o.images;
        self.fallbacks += o.fallbacks;
        self.audio_seconds += o.audio_seconds;
        self.audio_elapsed_ms += o.audio_elapsed_ms;
        self.errors += o.errors;
        self.prompt_tokens += o.prompt_tokens;
        self.completion_tokens += o.completion_tokens;
        self.cost_usd += o.cost_usd;
        self.duration.merge(&o.duration);
        self.ttft.merge(&o.ttft);
        self.queue_ms_sum += o.queue_ms_sum;
        self.queued += o.queued;
        self.tps_sum += o.tps_sum;
        self.tps_count += o.tps_count;
        self.cached_tokens += o.cached_tokens;
        self.cache_write_tokens += o.cache_write_tokens;
        self.cache_reported_prompt_tokens += o.cache_reported_prompt_tokens;
        self.prefill_tps_sum += o.prefill_tps_sum;
        self.prefill_tps_count += o.prefill_tps_count;
    }
}

#[derive(Debug, Deserialize, Default)]
pub struct UsageFilter {
    pub model: Option<String>,
    pub client: Option<String>,
    pub route: Option<String>,
}
impl UsageFilter {
    fn matches(&self, model: &str, client: &str, route: &str) -> bool {
        [
            (&self.model, model),
            (&self.client, client),
            (&self.route, route),
        ]
        .into_iter()
        .all(|(query, actual)| query.as_deref().is_none_or(|s| s.is_empty() || s == actual))
    }
}

/// Summary numbers for a set of requests.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Totals {
    pub images: u64,
    pub audio_seconds: f64,
    pub audio_rtf: Option<f64>,
    pub fallbacks: u64,
    pub requests: u64,
    pub errors: u64,
    pub error_rate: f64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cost_usd: f64,
    pub latency_p50_ms: Option<u64>,
    pub latency_p95_ms: Option<u64>,
    pub latency_p99_ms: Option<u64>,
    pub ttft_p50_ms: Option<u64>,
    pub ttft_p95_ms: Option<u64>,
    pub avg_tokens_per_sec: Option<f64>,
    pub avg_queue_ms: Option<u64>,
    pub queued_requests: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    /// Share of prompt tokens served from a cache, over requests that report caching.
    pub cache_hit_rate: Option<f64>,
    pub avg_prefill_tokens_per_sec: Option<f64>,
}

impl From<&Aggregate> for Totals {
    fn from(a: &Aggregate) -> Self {
        Self {
            images: a.images,
            fallbacks: a.fallbacks,
            audio_seconds: a.audio_seconds,
            audio_rtf: (a.audio_seconds > 0.)
                .then(|| a.audio_elapsed_ms as f64 / 1000. / a.audio_seconds),
            requests: a.requests,
            errors: a.errors,
            error_rate: if a.requests == 0 {
                0.0
            } else {
                a.errors as f64 / a.requests as f64
            },
            prompt_tokens: a.prompt_tokens,
            completion_tokens: a.completion_tokens,
            cost_usd: a.cost_usd,
            latency_p50_ms: a.duration.percentile(50.0),
            latency_p95_ms: a.duration.percentile(95.0),
            latency_p99_ms: a.duration.percentile(99.0),
            ttft_p50_ms: a.ttft.percentile(50.0),
            ttft_p95_ms: a.ttft.percentile(95.0),
            avg_tokens_per_sec: (a.tps_count > 0).then(|| a.tps_sum / a.tps_count as f64),
            avg_queue_ms: (a.queued > 0).then(|| a.queue_ms_sum / a.queued),
            queued_requests: a.queued,
            cached_tokens: a.cached_tokens,
            cache_write_tokens: a.cache_write_tokens,
            cache_hit_rate: (a.cache_reported_prompt_tokens > 0)
                .then(|| a.cached_tokens as f64 / a.cache_reported_prompt_tokens as f64),
            avg_prefill_tokens_per_sec: (a.prefill_tps_count > 0)
                .then(|| a.prefill_tps_sum / a.prefill_tps_count as f64),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SeriesPoint {
    pub start: DateTime<Utc>,
    pub requests: u64,
    pub errors: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cost_usd: f64,
    pub cached_tokens: u64,
    pub latency_p95_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Breakdown {
    pub key: String,
    #[serde(flatten)]
    pub totals: Totals,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureRecord {
    pub timestamp: DateTime<Utc>,
    pub model: String,
    pub client: String,
    pub route: String,
    pub endpoint: String,
    pub status: u16,
    pub error: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuSeriesPoint {
    pub start: DateTime<Utc>,
    pub samples: u64,
    pub avg_utilization_percent: Option<f32>,
    pub peak_utilization_percent: Option<f32>,
    pub avg_vram_used_bytes: u64,
    pub peak_vram_used_bytes: u64,
    pub avg_temperature_c: Option<f32>,
    pub peak_temperature_c: Option<f32>,
    pub avg_power_watts: Option<f32>,
    pub peak_power_watts: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuStats {
    pub index: usize,
    pub name: String,
    pub vram_total_bytes: u64,
    pub samples: u64,
    pub avg_utilization_percent: Option<f32>,
    pub peak_utilization_percent: Option<f32>,
    pub avg_vram_used_bytes: u64,
    pub peak_vram_used_bytes: u64,
    pub avg_temperature_c: Option<f32>,
    pub peak_temperature_c: Option<f32>,
    pub avg_power_watts: Option<f32>,
    pub peak_power_watts: Option<f32>,
    pub series: Vec<GpuSeriesPoint>,
    /// Per-minute samples for the last hour (populated on the 24h report).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub recent: Vec<GpuSeriesPoint>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatsReport {
    pub range: StatsRange,
    pub from: DateTime<Utc>,
    pub to: DateTime<Utc>,
    pub step_hours: i64,
    pub totals: Totals,
    pub series: Vec<SeriesPoint>,
    pub by_model: Vec<Breakdown>,
    pub by_client: Vec<Breakdown>,
    pub by_route: Vec<Breakdown>,
    pub by_preset: Vec<Breakdown>,
    pub by_endpoint: Vec<Breakdown>,
    pub by_status: Vec<Breakdown>,
    pub failures: Vec<FailureRecord>,
    pub gpus: Vec<GpuStats>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct GpuAggregate {
    index: usize,
    name: String,
    vram_total_bytes: u64,
    samples: u64,
    vram_used_sum: f64,
    vram_used_max: u64,
    util_sum: f64,
    util_count: u64,
    util_max: f32,
    temp_sum: f64,
    temp_count: u64,
    temp_max: f32,
    power_sum: f64,
    power_count: u64,
    power_max: f32,
}

impl GpuAggregate {
    fn add(&mut self, g: &GpuInfo) {
        self.index = g.index;
        self.name.clone_from(&g.name);
        if g.vram_total_bytes > 0 {
            self.vram_total_bytes = g.vram_total_bytes;
        }
        self.samples += 1;
        self.vram_used_sum += g.vram_used_bytes as f64;
        self.vram_used_max = self.vram_used_max.max(g.vram_used_bytes);
        if let Some(u) = g
            .details
            .utilization_percent
            .filter(|v| v.is_finite() && *v >= 0.0)
        {
            self.util_max = if self.util_count == 0 {
                u
            } else {
                self.util_max.max(u)
            };
            self.util_sum += f64::from(u);
            self.util_count += 1;
        }
        if let Some(t) = g.details.temperature_c.filter(|v| v.is_finite()) {
            self.temp_max = if self.temp_count == 0 {
                t
            } else {
                self.temp_max.max(t)
            };
            self.temp_sum += f64::from(t);
            self.temp_count += 1;
        }
        if let Some(p) = g
            .details
            .power_draw_watts
            .filter(|v| v.is_finite() && *v >= 0.0)
        {
            self.power_max = if self.power_count == 0 {
                p
            } else {
                self.power_max.max(p)
            };
            self.power_sum += f64::from(p);
            self.power_count += 1;
        }
    }

    fn merge(&mut self, o: &Self) {
        if o.samples == 0 {
            return;
        }
        self.index = o.index;
        if !o.name.is_empty() {
            self.name.clone_from(&o.name);
        }
        if o.vram_total_bytes > 0 {
            self.vram_total_bytes = o.vram_total_bytes;
        }
        self.samples += o.samples;
        self.vram_used_sum += o.vram_used_sum;
        self.vram_used_max = self.vram_used_max.max(o.vram_used_max);
        if o.util_count > 0 {
            self.util_max = if self.util_count == 0 {
                o.util_max
            } else {
                self.util_max.max(o.util_max)
            };
            self.util_sum += o.util_sum;
            self.util_count += o.util_count;
        }
        if o.temp_count > 0 {
            self.temp_max = if self.temp_count == 0 {
                o.temp_max
            } else {
                self.temp_max.max(o.temp_max)
            };
            self.temp_sum += o.temp_sum;
            self.temp_count += o.temp_count;
        }
        if o.power_count > 0 {
            self.power_max = if self.power_count == 0 {
                o.power_max
            } else {
                self.power_max.max(o.power_max)
            };
            self.power_sum += o.power_sum;
            self.power_count += o.power_count;
        }
    }

    fn to_point(&self, start: DateTime<Utc>) -> GpuSeriesPoint {
        GpuSeriesPoint {
            start,
            samples: self.samples,
            avg_utilization_percent: (self.util_count > 0)
                .then(|| (self.util_sum / self.util_count as f64) as f32),
            peak_utilization_percent: (self.util_count > 0).then_some(self.util_max),
            avg_vram_used_bytes: if self.samples > 0 {
                (self.vram_used_sum / self.samples as f64).round() as u64
            } else {
                0
            },
            peak_vram_used_bytes: self.vram_used_max,
            avg_temperature_c: (self.temp_count > 0)
                .then(|| (self.temp_sum / self.temp_count as f64) as f32),
            peak_temperature_c: (self.temp_count > 0).then_some(self.temp_max),
            avg_power_watts: (self.power_count > 0)
                .then(|| (self.power_sum / self.power_count as f64) as f32),
            peak_power_watts: (self.power_count > 0).then_some(self.power_max),
        }
    }
}

/// One persisted GPU aggregate row.
#[derive(Serialize, Deserialize)]
struct StoredGpuRow {
    hour: i64,
    gpu_key: String,
    #[serde(flatten)]
    agg: GpuAggregate,
}

/// One persisted aggregate row.
#[derive(Serialize, Deserialize)]
struct StoredRow {
    hour: i64,
    #[serde(flatten)]
    key: UsageKey,
    #[serde(flatten)]
    agg: Aggregate,
}

#[derive(Default)]
struct Inner {
    /// Hour (Unix seconds / 3600) → aggregates.
    hours: BTreeMap<i64, HashMap<UsageKey, Aggregate>>,
    /// Hour (Unix seconds / 3600) → GPU key → hardware aggregate.
    gpu_hours: BTreeMap<i64, HashMap<String, GpuAggregate>>,
    /// Minute (Unix seconds / 60) → GPU key → hardware aggregate (rolling last hour, in memory).
    gpu_minutes: BTreeMap<i64, HashMap<String, GpuAggregate>>,
    failures: VecDeque<FailureRecord>,
    dirty_days: HashSet<NaiveDate>,
    dirty_gpu_days: HashSet<NaiveDate>,
}

/// Usage statistics store; cheap to clone.
#[derive(Clone)]
pub struct UsageStore {
    inner: Arc<Mutex<Inner>>,
    dir: Option<PathBuf>,
    retention_days: i64,
}

impl UsageStore {
    /// In-memory store (tests, ephemeral controllers).
    pub fn in_memory() -> Self {
        Self {
            inner: Arc::default(),
            dir: None,
            retention_days: DEFAULT_RETENTION_DAYS,
        }
    }

    /// Store persisted below `dir`, loading the days still inside the retention period.
    pub fn open(dir: PathBuf) -> Self {
        let store = Self {
            inner: Arc::default(),
            dir: Some(dir),
            retention_days: DEFAULT_RETENTION_DAYS,
        };
        store.load();
        store
    }

    fn load(&self) {
        let Some(dir) = &self.dir else { return };
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let oldest = Utc::now().date_naive() - ChronoDuration::days(self.retention_days);
        let mut inner = self.lock();
        let mut loaded = 0usize;
        let mut loaded_gpu = 0usize;
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(day) = day_of(&path) {
                if day < oldest {
                    continue;
                }
                let rows: Vec<StoredRow> = match std::fs::read(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|bytes| serde_json::from_slice(&bytes).map_err(|e| e.to_string()))
                {
                    Ok(rows) => rows,
                    Err(err) => {
                        tracing::warn!("Skipping unreadable usage file {}: {err}", path.display());
                        continue;
                    }
                };
                for row in rows {
                    inner
                        .hours
                        .entry(row.hour)
                        .or_default()
                        .entry(row.key)
                        .or_default()
                        .merge(&row.agg);
                    loaded += 1;
                }
            } else if let Some(day) = gpu_day_of(&path) {
                if day < oldest {
                    continue;
                }
                let rows: Vec<StoredGpuRow> = match std::fs::read(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|bytes| serde_json::from_slice(&bytes).map_err(|e| e.to_string()))
                {
                    Ok(rows) => rows,
                    Err(err) => {
                        tracing::warn!(
                            "Skipping unreadable GPU usage file {}: {err}",
                            path.display()
                        );
                        continue;
                    }
                };
                for row in rows {
                    inner
                        .gpu_hours
                        .entry(row.hour)
                        .or_default()
                        .entry(row.gpu_key)
                        .or_default()
                        .merge(&row.agg);
                    loaded_gpu += 1;
                }
            }
        }
        tracing::debug!(
            "Loaded {loaded} usage and {loaded_gpu} GPU aggregates from {}",
            dir.display()
        );
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Folds a finished request into the statistics.
    pub fn record(&self, e: &RequestLogEntry) {
        let key = UsageKey {
            model: e.model.clone(),
            client: e.client.clone().unwrap_or_else(|| ANONYMOUS.to_string()),
            route: route_label(e),
            preset: e.preset.clone(),
            endpoint: e.path.clone(),
            status: e.status,
        };
        let hour = e.timestamp.timestamp().div_euclid(SECONDS_PER_HOUR);
        let mut inner = self.lock();
        inner
            .hours
            .entry(hour)
            .or_default()
            .entry(key.clone())
            .or_default()
            .add(e);
        inner.dirty_days.insert(e.timestamp.date_naive());
        if e.status >= 400 || e.error.is_some() {
            if inner.failures.len() >= MAX_FAILURES {
                inner.failures.pop_front();
            }
            inner.failures.push_back(FailureRecord {
                timestamp: e.timestamp,
                model: key.model,
                client: key.client,
                route: key.route,
                endpoint: key.endpoint,
                status: e.status,
                error: e
                    .error
                    .clone()
                    .unwrap_or_else(|| format!("HTTP {}", e.status)),
            });
        }
    }

    /// Folds a hardware snapshot's GPU readings into hourly and per-minute statistics.
    pub fn record_hardware(&self, snap: &HardwareSnapshot) {
        self.record_hardware_at(snap, Utc::now());
    }

    fn record_hardware_at(&self, snap: &HardwareSnapshot, at: DateTime<Utc>) {
        if snap.gpus.is_empty() {
            return;
        }
        let hour = at.timestamp().div_euclid(SECONDS_PER_HOUR);
        let minute = at.timestamp().div_euclid(SECONDS_PER_MINUTE);
        let mut inner = self.lock();
        for g in &snap.gpus {
            let key = gpu_stable_key(g);
            inner
                .gpu_hours
                .entry(hour)
                .or_default()
                .entry(key.clone())
                .or_default()
                .add(g);
            inner
                .gpu_minutes
                .entry(minute)
                .or_default()
                .entry(key)
                .or_default()
                .add(g);
        }
        inner.dirty_gpu_days.insert(at.date_naive());
        // Keep only the last ~65 minutes in memory for the per-minute view.
        let keep_since = minute - RECENT_GPU_MINUTES - 5;
        if inner
            .gpu_minutes
            .first_key_value()
            .is_some_and(|(&k, _)| k < keep_since)
        {
            inner.gpu_minutes = inner.gpu_minutes.split_off(&keep_since);
        }
    }

    /// Writes changed days to disk and drops data older than the retention period.
    pub fn flush(&self) {
        let Some(dir) = &self.dir else { return };
        let oldest = Utc::now().date_naive() - ChronoDuration::days(self.retention_days);
        let (days, snapshot, gpu_days, gpu_snapshot) = {
            let mut inner = self.lock();
            let oldest_hour = day_start_hour(oldest);
            inner.hours = inner.hours.split_off(&oldest_hour);
            inner.gpu_hours = inner.gpu_hours.split_off(&oldest_hour);
            let days: Vec<NaiveDate> = inner.dirty_days.drain().filter(|d| *d >= oldest).collect();
            let snapshot: Vec<(NaiveDate, Vec<StoredRow>)> = days
                .iter()
                .map(|day| {
                    let start = day_start_hour(*day);
                    let rows = inner
                        .hours
                        .range(start..start + HOURS_PER_DAY)
                        .flat_map(|(hour, map)| {
                            map.iter().map(|(key, agg)| StoredRow {
                                hour: *hour,
                                key: key.clone(),
                                agg: agg.clone(),
                            })
                        })
                        .collect();
                    (*day, rows)
                })
                .collect();
            let gpu_days: Vec<NaiveDate> = inner
                .dirty_gpu_days
                .drain()
                .filter(|d| *d >= oldest)
                .collect();
            let gpu_snapshot: Vec<(NaiveDate, Vec<StoredGpuRow>)> = gpu_days
                .iter()
                .map(|day| {
                    let start = day_start_hour(*day);
                    let rows = inner
                        .gpu_hours
                        .range(start..start + HOURS_PER_DAY)
                        .flat_map(|(hour, map)| {
                            map.iter().map(|(gpu_key, agg)| StoredGpuRow {
                                hour: *hour,
                                gpu_key: gpu_key.clone(),
                                agg: agg.clone(),
                            })
                        })
                        .collect();
                    (*day, rows)
                })
                .collect();
            (days, snapshot, gpu_days, gpu_snapshot)
        };
        if days.is_empty() && gpu_days.is_empty() {
            self.prune_files(dir, oldest);
            return;
        }
        if let Err(err) = std::fs::create_dir_all(dir) {
            tracing::warn!("Cannot create usage directory {}: {err}", dir.display());
            return;
        }
        for (day, rows) in snapshot {
            let path = dir.join(format!("{day}.{FILE_EXTENSION}"));
            let result = serde_json::to_vec(&rows)
                .map_err(std::io::Error::other)
                .and_then(|bytes| write_atomic(&path, &bytes));
            if let Err(err) = result {
                tracing::warn!("Cannot write usage file {}: {err}", path.display());
                self.lock().dirty_days.insert(day);
            }
        }
        for (day, rows) in gpu_snapshot {
            let path = dir.join(format!("{GPU_FILE_PREFIX}{day}.{FILE_EXTENSION}"));
            let result = serde_json::to_vec(&rows)
                .map_err(std::io::Error::other)
                .and_then(|bytes| write_atomic(&path, &bytes));
            if let Err(err) = result {
                tracing::warn!("Cannot write GPU usage file {}: {err}", path.display());
                self.lock().dirty_gpu_days.insert(day);
            }
        }
        self.prune_files(dir, oldest);
    }

    fn prune_files(&self, dir: &Path, oldest: NaiveDate) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for path in entries.flatten().map(|e| e.path()) {
            if day_of(&path)
                .or_else(|| gpu_day_of(&path))
                .is_some_and(|d| d < oldest)
                && let Err(err) = std::fs::remove_file(&path)
            {
                tracing::warn!("Cannot remove old usage file {}: {err}", path.display());
            }
        }
    }

    /// Clears all statistics (memory and disk).
    pub fn clear(&self) {
        let (days, gpu_days): (Vec<NaiveDate>, Vec<NaiveDate>) = {
            let mut inner = self.lock();
            let days = inner
                .hours
                .keys()
                .map(|h| hour_to_time(*h).date_naive())
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            let gpu_days = inner
                .gpu_hours
                .keys()
                .map(|h| hour_to_time(*h).date_naive())
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            *inner = Inner::default();
            (days, gpu_days)
        };
        if let Some(dir) = &self.dir {
            for day in days {
                let path = dir.join(format!("{day}.{FILE_EXTENSION}"));
                if path.exists()
                    && let Err(err) = std::fs::remove_file(&path)
                {
                    tracing::warn!("Cannot remove usage file {}: {err}", path.display());
                }
            }
            for day in gpu_days {
                let path = dir.join(format!("{GPU_FILE_PREFIX}{day}.{FILE_EXTENSION}"));
                if path.exists()
                    && let Err(err) = std::fs::remove_file(&path)
                {
                    tracing::warn!("Cannot remove GPU usage file {}: {err}", path.display());
                }
            }
        }
    }

    pub fn report(&self, range: StatsRange) -> StatsReport {
        self.report_at(range, Utc::now())
    }

    fn report_at(&self, range: StatsRange, now: DateTime<Utc>) -> StatsReport {
        self.filtered(range, now, &UsageFilter::default(), false)
    }

    pub fn filtered(
        &self,
        range: StatsRange,
        now: DateTime<Utc>,
        filter: &UsageFilter,
        all_models: bool,
    ) -> StatsReport {
        let step = range.step_hours();
        let now_hour = now.timestamp().div_euclid(SECONDS_PER_HOUR);
        // Align the window to whole steps so chart points cover equal time.
        let end_hour = (now_hour + 1).div_euclid(step) * step
            + if (now_hour + 1) % step == 0 { 0 } else { step };
        let start_hour = end_hour - range.hours();

        let inner = self.lock();
        let mut total = Aggregate::default();
        let mut series: Vec<Aggregate> =
            vec![Aggregate::default(); (range.hours() / step) as usize];
        let mut dims: [HashMap<String, Aggregate>; 6] = Default::default();
        for (hour, map) in inner.hours.range(start_hour..end_hour) {
            let slot = ((hour - start_hour) / step) as usize;
            for (key, agg) in map {
                if !filter.matches(&key.model, &key.client, &key.route) {
                    continue;
                }
                total.merge(agg);
                if let Some(point) = series.get_mut(slot) {
                    point.merge(agg);
                }
                let labels = [
                    key.model.clone(),
                    key.client.clone(),
                    key.route.clone(),
                    key.preset.clone().unwrap_or_default(),
                    key.endpoint.clone(),
                    key.status.to_string(),
                ];
                for (dim, label) in dims.iter_mut().zip(labels) {
                    dim.entry(label).or_default().merge(agg);
                }
            }
        }
        let n_slots = (range.hours() / step) as usize;
        let mut gpu_totals: HashMap<String, GpuAggregate> = HashMap::new();
        let mut gpu_series: HashMap<String, Vec<GpuAggregate>> = HashMap::new();
        for (hour, map) in inner.gpu_hours.range(start_hour..end_hour) {
            let slot = ((hour - start_hour) / step) as usize;
            for (gpu_key, agg) in map {
                gpu_totals.entry(gpu_key.clone()).or_default().merge(agg);
                let vec = gpu_series
                    .entry(gpu_key.clone())
                    .or_insert_with(|| vec![GpuAggregate::default(); n_slots]);
                if let Some(point) = vec.get_mut(slot) {
                    point.merge(agg);
                }
            }
        }

        let mut gpu_recent: HashMap<String, Vec<GpuSeriesPoint>> = HashMap::new();
        if range == StatsRange::Day {
            let end_min = now.timestamp().div_euclid(SECONDS_PER_MINUTE) + 1;
            let start_min = end_min - RECENT_GPU_MINUTES;
            let mut buckets: HashMap<String, Vec<GpuAggregate>> = HashMap::new();
            for (min, map) in inner.gpu_minutes.range(start_min..end_min) {
                let slot = (min - start_min) as usize;
                for (gpu_key, agg) in map {
                    gpu_totals
                        .entry(gpu_key.clone())
                        .or_insert_with(|| agg.clone());
                    let vec = buckets.entry(gpu_key.clone()).or_insert_with(|| {
                        vec![GpuAggregate::default(); RECENT_GPU_MINUTES as usize]
                    });
                    if let Some(point) = vec.get_mut(slot) {
                        point.merge(agg);
                    }
                }
            }
            for (gpu_key, vec) in buckets {
                gpu_recent.insert(
                    gpu_key,
                    vec.iter()
                        .enumerate()
                        .map(|(i, a)| a.to_point(minute_to_time(start_min + i as i64)))
                        .collect(),
                );
            }
        }

        let from = hour_to_time(start_hour);
        let failures = inner
            .failures
            .iter()
            .rev()
            .filter(|f| f.timestamp >= from && filter.matches(&f.model, &f.client, &f.route))
            .take(FAILURES_IN_REPORT)
            .cloned()
            .collect();
        drop(inner);

        let mut gpus: Vec<GpuStats> = gpu_totals
            .into_iter()
            .map(|(gpu_key, tot)| {
                let summary = tot.to_point(from);
                let series = gpu_series
                    .remove(&gpu_key)
                    .unwrap_or_else(|| vec![GpuAggregate::default(); n_slots])
                    .iter()
                    .enumerate()
                    .map(|(i, a)| a.to_point(hour_to_time(start_hour + i as i64 * step)))
                    .collect();
                let recent = gpu_recent.remove(&gpu_key).unwrap_or_default();
                GpuStats {
                    index: tot.index,
                    name: tot.name,
                    vram_total_bytes: tot.vram_total_bytes,
                    samples: summary.samples,
                    avg_utilization_percent: summary.avg_utilization_percent,
                    peak_utilization_percent: summary.peak_utilization_percent,
                    avg_vram_used_bytes: summary.avg_vram_used_bytes,
                    peak_vram_used_bytes: summary.peak_vram_used_bytes,
                    avg_temperature_c: summary.avg_temperature_c,
                    peak_temperature_c: summary.peak_temperature_c,
                    avg_power_watts: summary.avg_power_watts,
                    peak_power_watts: summary.peak_power_watts,
                    series,
                    recent,
                }
            })
            .collect();
        gpus.sort_by(|a, b| a.index.cmp(&b.index).then_with(|| a.name.cmp(&b.name)));

        let [
            by_model,
            by_client,
            by_route,
            mut by_preset,
            by_endpoint,
            by_status,
        ] = {
            let mut index = 0;
            dims.map(|map| {
                let mut rows = breakdown(map);
                if index > 0 || !all_models {
                    rows.truncate(TOP_ENTRIES);
                }
                index += 1;
                rows
            })
        };
        by_preset.retain(|b| !b.key.is_empty());
        StatsReport {
            range,
            from,
            to: hour_to_time(end_hour),
            step_hours: step,
            totals: Totals::from(&total),
            series: series
                .iter()
                .enumerate()
                .map(|(i, a)| SeriesPoint {
                    start: hour_to_time(start_hour + i as i64 * step),
                    requests: a.requests,
                    errors: a.errors,
                    prompt_tokens: a.prompt_tokens,
                    completion_tokens: a.completion_tokens,
                    cost_usd: a.cost_usd,
                    cached_tokens: a.cached_tokens,
                    latency_p95_ms: a.duration.percentile(95.0),
                })
                .collect(),
            by_model,
            by_client,
            by_route,
            by_preset,
            by_endpoint,
            by_status,
            failures,
            gpus,
        }
    }
}

fn breakdown(map: HashMap<String, Aggregate>) -> Vec<Breakdown> {
    let mut list: Vec<Breakdown> = map
        .iter()
        .map(|(key, agg)| Breakdown {
            key: key.clone(),
            totals: Totals::from(agg),
        })
        .collect();
    list.sort_by(|a, b| {
        b.totals
            .requests
            .cmp(&a.totals.requests)
            .then_with(|| a.key.cmp(&b.key))
    });
    list
}

/// Where a request ran: an external provider, a cluster node, or this server.
fn route_label(e: &RequestLogEntry) -> String {
    e.provider
        .clone()
        .or_else(|| e.node.clone())
        .unwrap_or_else(|| LOCAL_ROUTE.to_string())
}

fn gpu_stable_key(g: &GpuInfo) -> String {
    g.details
        .pci_bus_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{}:{}", g.index, g.name))
}

fn day_start_hour(day: NaiveDate) -> i64 {
    day.and_hms_opt(0, 0, 0)
        .map_or(0, |t| t.and_utc().timestamp().div_euclid(SECONDS_PER_HOUR))
}

fn hour_to_time(hour: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(hour * SECONDS_PER_HOUR, 0)
        .single()
        .unwrap_or_default()
}

fn minute_to_time(minute: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(minute * SECONDS_PER_MINUTE, 0)
        .single()
        .unwrap_or_default()
}

fn day_of(path: &Path) -> Option<NaiveDate> {
    if path.extension().and_then(|e| e.to_str()) != Some(FILE_EXTENSION) {
        return None;
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok())
}

fn gpu_day_of(path: &Path) -> Option<NaiveDate> {
    if path.extension().and_then(|e| e.to_str()) != Some(FILE_EXTENSION) {
        return None;
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_prefix(GPU_FILE_PREFIX))
        .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn entry(
        model: &str,
        client: Option<&str>,
        status: u16,
        duration_ms: u64,
        at: DateTime<Utc>,
    ) -> RequestLogEntry {
        RequestLogEntry {
            local_generation: None,
            id: Uuid::new_v4(),
            timestamp: at,
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            model: model.into(),
            status,
            streaming: true,
            duration_ms,
            ttft_ms: Some(duration_ms / 10),
            queue_ms: None,
            prompt_tokens: Some(100),
            completion_tokens: Some(50),
            tokens_per_sec: Some(40.0),
            request_preview: String::new(),
            response_preview: String::new(),
            error: (status >= 400).then(|| "boom".to_string()),
            node: None,
            client: client.map(str::to_string),
            provider: None,
            preset: None,
            cost_usd: Some(0.001),
            cached_tokens: Some(40),
            cache_write_tokens: None,
            prefill_tps: Some(900.0),
            ..Default::default()
        }
    }

    #[test]
    fn histogram_percentiles_are_close() {
        let mut h = Histogram::default();
        for ms in 1..=1000 {
            h.add(ms);
        }
        let p50 = h.percentile(50.0).unwrap();
        let p95 = h.percentile(95.0).unwrap();
        assert!((350..=750).contains(&p50), "p50 {p50}");
        assert!((750..=1000).contains(&p95), "p95 {p95}");
        assert_eq!(Histogram::default().percentile(50.0), None);
    }

    #[test]
    fn filtered_metrics_and_failure_history_use_the_same_population() {
        let store = UsageStore::in_memory();
        let now = Utc::now();
        let mut e = entry("speech", Some("studio"), 200, 2000, now);
        e.audio_seconds = Some(8.);
        e.previous_targets = vec!["first".into(), "second".into()];
        store.record(&e);
        let mut other = entry("picture", Some("studio"), 200, 200, now);
        other.images = 3;
        store.record(&other);
        store.record(&entry("speech", None, 503, 20, now));
        let filter = UsageFilter {
            model: Some("speech".into()),
            client: Some("studio".into()),
            route: Some("local".into()),
        };
        let report = store.filtered(StatsRange::Day, now, &filter, false);
        assert_eq!(report.totals.audio_rtf, Some(0.25));
        assert_eq!(report.totals.fallbacks, 2);
        assert_eq!(report.totals.requests, 1);
        assert_eq!(report.totals.images, 0);
        assert!(report.failures.is_empty());
        assert_eq!(store.report_at(StatsRange::Day, now).totals.images, 3);
    }

    #[test]
    fn report_aggregates_totals_breakdowns_and_failures() {
        let store = UsageStore::in_memory();
        let now = Utc::now();
        store.record(&entry("a", Some("key:webui"), 200, 800, now));
        store.record(&entry("a", Some("key:webui"), 200, 1200, now));
        store.record(&entry("b", None, 503, 20, now));
        store.record(&entry("old", None, 200, 100, now - ChronoDuration::days(3)));

        let day = store.report_at(StatsRange::Day, now);
        assert_eq!(day.totals.requests, 3);
        assert_eq!(day.totals.errors, 1);
        assert_eq!(day.totals.prompt_tokens, 300);
        assert_eq!(day.series.len(), 24);
        assert_eq!(day.series.iter().map(|p| p.requests).sum::<u64>(), 3);
        assert_eq!(day.by_model[0].key, "a");
        assert_eq!(day.by_model[0].totals.requests, 2);
        assert!(day.by_client.iter().any(|b| b.key == "anonymous"));
        assert_eq!(day.by_route[0].key, "local");
        assert_eq!(day.failures.len(), 1);
        assert_eq!(day.failures[0].status, 503);
        assert!((day.totals.cost_usd - 0.003).abs() < 1e-9);
        assert_eq!(day.totals.cached_tokens, 120);
        assert!((day.totals.cache_hit_rate.unwrap() - 0.4).abs() < 1e-9);
        assert_eq!(day.totals.avg_prefill_tokens_per_sec, Some(900.0));

        let week = store.report_at(StatsRange::Week, now);
        assert_eq!(week.totals.requests, 4);
        assert_eq!(week.series.len(), 28);
    }

    #[test]
    fn persists_and_reloads() {
        let dir = std::env::temp_dir().join(format!("enif-usage-test-{}", Uuid::new_v4()));
        let store = UsageStore::open(dir.clone());
        let now = Utc::now();
        store.record(&entry("a", Some("alice"), 200, 500, now));
        store.flush();
        let reopened = UsageStore::open(dir.clone());
        let report = reopened.report_at(StatsRange::Day, now);
        assert_eq!(report.totals.requests, 1);
        assert_eq!(report.by_client[0].key, "alice");
        reopened.clear();
        assert_eq!(reopened.report_at(StatsRange::Day, now).totals.requests, 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn records_persists_and_aggregates_gpu_history() {
        let dir = std::env::temp_dir().join(format!("enif-gpu-usage-test-{}", Uuid::new_v4()));
        let store = UsageStore::open(dir.clone());
        let now = Utc::now();
        let snap = |util: f32, vram_gib: u64, temp: f32, power: f32| HardwareSnapshot {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_brand: "Test CPU".into(),
            cpu_physical_cores: 8,
            cpu_logical_cores: 16,
            cpu_usage_percent: 10.0,
            cpu_details: Default::default(),
            ram_total_bytes: 64 << 30,
            ram_used_bytes: 16 << 30,
            ram_available_bytes: 48 << 30,
            gpus: vec![GpuInfo {
                index: 0,
                name: "NVIDIA GeForce RTX 3090".into(),
                vendor: enif_hw::GpuVendor::Nvidia,
                vram_total_bytes: 24 << 30,
                vram_used_bytes: vram_gib << 30,
                vram_free_bytes: (24 - vram_gib) << 30,
                vram_budget_bytes: 24 << 30,
                is_integrated: false,
                is_unified_memory: false,
                supported_backends: vec![enif_core::BackendPreference::Cuda],
                details: enif_hw::GpuDetails {
                    utilization_percent: Some(util),
                    temperature_c: Some(temp),
                    power_draw_watts: Some(power),
                    pci_bus_id: Some("0000:01:00.0".into()),
                    ..Default::default()
                },
            }],
            recommended_backend: enif_core::BackendPreference::Cuda,
        };

        store.record_hardware_at(
            &snap(20.0, 10, 50.0, 100.0),
            now - ChronoDuration::minutes(2),
        );
        store.record_hardware_at(&snap(80.0, 20, 70.0, 300.0), now);
        let report = store.report_at(StatsRange::Day, now);
        assert_eq!(report.gpus.len(), 1);
        let gpu = &report.gpus[0];
        assert_eq!(gpu.samples, 2);
        assert_eq!(gpu.avg_utilization_percent, Some(50.0));
        assert_eq!(gpu.peak_utilization_percent, Some(80.0));
        assert_eq!(gpu.avg_vram_used_bytes, 15 << 30);
        assert_eq!(gpu.peak_vram_used_bytes, 20 << 30);
        assert_eq!(gpu.avg_temperature_c, Some(60.0));
        assert_eq!(gpu.peak_temperature_c, Some(70.0));
        assert_eq!(gpu.avg_power_watts, Some(200.0));
        assert_eq!(gpu.peak_power_watts, Some(300.0));
        assert_eq!(gpu.series.len(), 24);
        assert_eq!(gpu.recent.len(), 60);

        store.flush();
        let reopened = UsageStore::open(dir.clone());
        let reloaded = reopened.report_at(StatsRange::Day, now);
        assert_eq!(reloaded.gpus.len(), 1);
        assert_eq!(reloaded.gpus[0].samples, 2);
        assert_eq!(reloaded.gpus[0].peak_utilization_percent, Some(80.0));

        reopened.clear();
        assert!(reopened.report_at(StatsRange::Day, now).gpus.is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }
}
