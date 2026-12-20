//! Prometheus text-format metrics endpoint (`GET /metrics`).

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use enif_hw::HardwareSnapshot;
use enif_runtime::{ModelPhase, SchedulerSnapshot};

use crate::cluster::{ClusterView, NodeHealth};
use crate::gateway::{RequestLogEntry, ServerState};

pub const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Monotonic cumulative gateway counters exposed as Prometheus counters.
#[derive(Clone, Default)]
pub struct RequestCounters {
    inner: Arc<CountersInner>,
}

#[derive(Default)]
struct CountersInner {
    requests_total: AtomicU64,
    request_errors_total: AtomicU64,
    prompt_tokens_total: AtomicU64,
    completion_tokens_total: AtomicU64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CounterSnapshot {
    pub requests_total: u64,
    pub request_errors_total: u64,
    pub prompt_tokens_total: u64,
    pub completion_tokens_total: u64,
}

impl RequestCounters {
    pub fn record(&self, entry: &RequestLogEntry) {
        self.inner.requests_total.fetch_add(1, Ordering::Relaxed);
        if entry.status >= 400 || entry.error.is_some() {
            self.inner
                .request_errors_total
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Some(prompt) = entry.prompt_tokens {
            self.inner
                .prompt_tokens_total
                .fetch_add(prompt, Ordering::Relaxed);
        }
        if let Some(completion) = entry.completion_tokens {
            self.inner
                .completion_tokens_total
                .fetch_add(completion, Ordering::Relaxed);
        }
    }

    pub fn snapshot(&self) -> CounterSnapshot {
        CounterSnapshot {
            requests_total: self.inner.requests_total.load(Ordering::Relaxed),
            request_errors_total: self.inner.request_errors_total.load(Ordering::Relaxed),
            prompt_tokens_total: self.inner.prompt_tokens_total.load(Ordering::Relaxed),
            completion_tokens_total: self.inner.completion_tokens_total.load(Ordering::Relaxed),
        }
    }
}

/// Escapes a Prometheus label value per the text exposition format spec.
pub fn escape_label_value(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '"' => out.push_str("\\\""),
            other => out.push(other),
        }
    }
    out
}

/// Renders all Enif metrics in Prometheus text exposition format (version 0.0.4).
pub fn render(
    scheduler: &SchedulerSnapshot,
    hardware: &HardwareSnapshot,
    cluster: &ClusterView,
    counters: CounterSnapshot,
) -> String {
    let mut out = String::with_capacity(2048);

    let _ = writeln!(out, "# HELP enif_up Whether the Enif server is running.");
    let _ = writeln!(out, "# TYPE enif_up gauge");
    let _ = writeln!(out, "enif_up 1");

    let loaded = scheduler
        .models
        .iter()
        .filter(|m| m.phase != ModelPhase::Unloading)
        .count();
    let _ = writeln!(
        out,
        "# HELP enif_loaded_models Number of currently loaded or loading model slots."
    );
    let _ = writeln!(out, "# TYPE enif_loaded_models gauge");
    let _ = writeln!(out, "enif_loaded_models {loaded}");

    let _ = writeln!(
        out,
        "# HELP enif_slot_vram_bytes VRAM bytes attributed to each scheduled model slot."
    );
    let _ = writeln!(out, "# TYPE enif_slot_vram_bytes gauge");
    for model in &scheduler.models {
        let model_label = escape_label_value(&model.model_id);
        let _ = writeln!(
            out,
            "enif_slot_vram_bytes{{model=\"{model_label}\"}} {}",
            model.vram_bytes
        );
    }

    let _ = writeln!(
        out,
        "# HELP enif_queue_depth Number of requests waiting in the scheduler queue."
    );
    let _ = writeln!(out, "# TYPE enif_queue_depth gauge");
    let _ = writeln!(out, "enif_queue_depth {}", scheduler.queue.len());

    let oldest_wait_secs = scheduler
        .queue
        .iter()
        .map(|q| q.waiting_ms)
        .max()
        .unwrap_or(0) as f64
        / 1000.0;
    let _ = writeln!(
        out,
        "# HELP enif_queue_oldest_wait_seconds Wait time in seconds of the oldest queued request."
    );
    let _ = writeln!(out, "# TYPE enif_queue_oldest_wait_seconds gauge");
    let _ = writeln!(out, "enif_queue_oldest_wait_seconds {oldest_wait_secs}");

    let _ = writeln!(
        out,
        "# HELP enif_gpu_vram_used_bytes Used GPU memory in bytes."
    );
    let _ = writeln!(out, "# TYPE enif_gpu_vram_used_bytes gauge");
    for gpu in &hardware.gpus {
        let name = escape_label_value(&gpu.name);
        let _ = writeln!(
            out,
            "enif_gpu_vram_used_bytes{{index=\"{}\",name=\"{name}\"}} {}",
            gpu.index, gpu.vram_used_bytes
        );
    }

    let _ = writeln!(
        out,
        "# HELP enif_gpu_vram_total_bytes Total GPU memory in bytes."
    );
    let _ = writeln!(out, "# TYPE enif_gpu_vram_total_bytes gauge");
    for gpu in &hardware.gpus {
        let name = escape_label_value(&gpu.name);
        let _ = writeln!(
            out,
            "enif_gpu_vram_total_bytes{{index=\"{}\",name=\"{name}\"}} {}",
            gpu.index, gpu.vram_total_bytes
        );
    }

    let _ = writeln!(
        out,
        "# HELP enif_gpu_utilization_percent Current GPU compute utilization percentage."
    );
    let _ = writeln!(out, "# TYPE enif_gpu_utilization_percent gauge");
    for gpu in &hardware.gpus {
        if let Some(util) = gpu.details.utilization_percent.filter(|u| u.is_finite()) {
            let name = escape_label_value(&gpu.name);
            let _ = writeln!(
                out,
                "enif_gpu_utilization_percent{{index=\"{}\",name=\"{name}\"}} {util}",
                gpu.index
            );
        }
    }

    let _ = writeln!(
        out,
        "# HELP enif_requests_total Total inference requests handled since startup."
    );
    let _ = writeln!(out, "# TYPE enif_requests_total counter");
    let _ = writeln!(out, "enif_requests_total {}", counters.requests_total);

    let _ = writeln!(
        out,
        "# HELP enif_request_errors_total Total failed inference requests since startup."
    );
    let _ = writeln!(out, "# TYPE enif_request_errors_total counter");
    let _ = writeln!(
        out,
        "enif_request_errors_total {}",
        counters.request_errors_total
    );

    let _ = writeln!(
        out,
        "# HELP enif_prompt_tokens_total Total prompt tokens processed since startup."
    );
    let _ = writeln!(out, "# TYPE enif_prompt_tokens_total counter");
    let _ = writeln!(
        out,
        "enif_prompt_tokens_total {}",
        counters.prompt_tokens_total
    );

    let _ = writeln!(
        out,
        "# HELP enif_completion_tokens_total Total completion tokens generated since startup."
    );
    let _ = writeln!(out, "# TYPE enif_completion_tokens_total counter");
    let _ = writeln!(
        out,
        "enif_completion_tokens_total {}",
        counters.completion_tokens_total
    );

    let nodes_total = cluster.nodes.len();
    let nodes_online = cluster
        .nodes
        .iter()
        .filter(|n| n.health == NodeHealth::Online)
        .count();
    let _ = writeln!(
        out,
        "# HELP enif_cluster_nodes_online Number of online cluster worker nodes."
    );
    let _ = writeln!(out, "# TYPE enif_cluster_nodes_online gauge");
    let _ = writeln!(out, "enif_cluster_nodes_online {nodes_online}");

    let _ = writeln!(
        out,
        "# HELP enif_cluster_nodes_total Total number of configured cluster worker nodes."
    );
    let _ = writeln!(out, "# TYPE enif_cluster_nodes_total gauge");
    let _ = writeln!(out, "enif_cluster_nodes_total {nodes_total}");

    out
}

/// `GET /metrics` handler (protected by `control_auth_middleware`).
pub async fn handle_metrics(State(state): State<ServerState>) -> Response {
    let cfg = state.config.read().await.clone();
    let hardware = state.hardware.read().await.clone();
    let scheduler = state.scheduler.snapshot();
    let cluster = state.cluster.view(&cfg).await;
    let counters = state.metrics.snapshot();
    let body = render(&scheduler, &hardware, &cluster, counters);
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, PROMETHEUS_CONTENT_TYPE)],
        body,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::NodeView;
    use enif_core::BackendPreference;
    use enif_hw::{CpuDetails, GpuDetails, GpuInfo, GpuVendor};
    use enif_runtime::{QueuedRequest, ScheduledModel};
    use std::collections::HashMap;

    #[test]
    fn label_escaping_handles_backslash_quotes_and_newlines() {
        assert_eq!(escape_label_value("a\\b\"c\nd"), "a\\\\b\\\"c\\nd");
    }

    #[test]
    fn renders_all_expected_prometheus_metrics_and_headers() {
        let scheduler = SchedulerSnapshot {
            models: vec![
                ScheduledModel {
                    placement: Default::default(),
                    model_id: "org/model\"1\\v2\nline".into(),
                    phase: ModelPhase::Ready,
                    in_flight: 1,
                    vram_bytes: 1234,
                    pinned: false,
                    cpu_only: false,
                },
                ScheduledModel {
                    placement: Default::default(),
                    model_id: "unloading-model".into(),
                    phase: ModelPhase::Unloading,
                    in_flight: 0,
                    vram_bytes: 99,
                    pinned: false,
                    cpu_only: false,
                },
            ],
            queue: vec![QueuedRequest {
                model_id: "m".into(),
                waiting_ms: 2500,
                position: 1,
                estimated_wait_ms: None,
                client: None,
            }],
            vram_budget_bytes: None,
            max_loaded_models: 2,
        };
        let hardware = HardwareSnapshot {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_brand: "test".into(),
            cpu_physical_cores: 4,
            cpu_logical_cores: 8,
            cpu_usage_percent: 10.0,
            cpu_details: CpuDetails::default(),
            ram_total_bytes: 1000,
            ram_used_bytes: 500,
            ram_available_bytes: 500,
            gpus: vec![GpuInfo {
                index: 0,
                name: "GPU \"Alpha\"".into(),
                vendor: GpuVendor::Nvidia,
                vram_total_bytes: 24_000,
                vram_used_bytes: 12_000,
                vram_free_bytes: 12_000,
                vram_budget_bytes: 22_000,
                is_integrated: false,
                is_unified_memory: false,
                supported_backends: vec![BackendPreference::Cuda],
                details: GpuDetails {
                    utilization_percent: Some(42.5),
                    ..Default::default()
                },
            }],
            recommended_backend: BackendPreference::Cuda,
        };
        let node = |name: &str, health: NodeHealth| NodeView {
            name: name.into(),
            url: format!("http://{name}"),
            enabled: true,
            health,
            error: None,
            latency_ms: None,
            last_seen: None,
            hardware: None,
            slots: Vec::new(),
            scheduler: SchedulerSnapshot::default(),
            models: Vec::new(),
            forwarding: 0,
            converter_tools: None,
        };
        let cluster = ClusterView {
            accept_replicas: false,
            allow_worker_registration: false,
            replicate: HashMap::new(),
            transfers: HashMap::new(),
            enabled: true,
            serve_locally: true,
            nodes: vec![
                node("w1", NodeHealth::Online),
                node("w2", NodeHealth::Offline),
            ],
        };
        let counters = CounterSnapshot {
            requests_total: 10,
            request_errors_total: 2,
            prompt_tokens_total: 300,
            completion_tokens_total: 150,
        };

        let text = render(&scheduler, &hardware, &cluster, counters);
        for metric in [
            "enif_up",
            "enif_loaded_models",
            "enif_slot_vram_bytes",
            "enif_queue_depth",
            "enif_queue_oldest_wait_seconds",
            "enif_gpu_vram_used_bytes",
            "enif_gpu_vram_total_bytes",
            "enif_gpu_utilization_percent",
            "enif_requests_total",
            "enif_request_errors_total",
            "enif_prompt_tokens_total",
            "enif_completion_tokens_total",
            "enif_cluster_nodes_online",
            "enif_cluster_nodes_total",
        ] {
            assert!(
                text.contains(&format!("# HELP {metric} ")),
                "missing HELP for {metric}"
            );
            assert!(
                text.contains(&format!("# TYPE {metric} ")),
                "missing TYPE for {metric}"
            );
        }
        assert!(text.contains("enif_up 1\n"));
        assert!(text.contains("enif_loaded_models 1\n"));
        assert!(
            text.contains("enif_slot_vram_bytes{model=\"org/model\\\"1\\\\v2\\nline\"} 1234\n")
        );
        assert!(text.contains("enif_queue_depth 1\n"));
        assert!(text.contains("enif_queue_oldest_wait_seconds 2.5\n"));
        assert!(
            text.contains(
                "enif_gpu_vram_used_bytes{index=\"0\",name=\"GPU \\\"Alpha\\\"\"} 12000\n"
            )
        );
        assert!(
            text.contains(
                "enif_gpu_vram_total_bytes{index=\"0\",name=\"GPU \\\"Alpha\\\"\"} 24000\n"
            )
        );
        assert!(text.contains(
            "enif_gpu_utilization_percent{index=\"0\",name=\"GPU \\\"Alpha\\\"\"} 42.5\n"
        ));
        assert!(text.contains("enif_requests_total 10\n"));
        assert!(text.contains("enif_request_errors_total 2\n"));
        assert!(text.contains("enif_prompt_tokens_total 300\n"));
        assert!(text.contains("enif_completion_tokens_total 150\n"));
        assert!(text.contains("enif_cluster_nodes_online 1\n"));
        assert!(text.contains("enif_cluster_nodes_total 2\n"));
    }
}
