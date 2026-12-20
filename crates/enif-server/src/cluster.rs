//! Cluster master: load-balances `/v1` requests across this server and worker Enif servers.
//!
//! Workers are ordinary Enif installs. The master polls each worker's `/enif/status` and
//! `/enif/models` (authenticated with an Operator-scope API key created on the worker) and, per
//! request, picks the node where the model is cheapest to serve:
//!
//! 1. already loaded and ready, 2. loading, 3. fits next to the loaded models, 4. needs a swap;
//!
//! plus a penalty for running and queued requests on the node. A model that is busy on one node
//! gets a second copy on another node that can load it without evicting anything. Each node's
//! own scheduler still queues and swaps for its GPUs.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use enif_core::{AppConfig, ClusterNode};
use enif_hw::HardwareSnapshot;
use enif_runtime::{ConverterToolsStatus, LoadedSlotInfo, ModelPhase, SchedulerSnapshot};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::RwLock;

use crate::gateway::EnifStatusResponse;

const POLL_INTERVAL: Duration = Duration::from_secs(3);
const POLL_TIMEOUT: Duration = Duration::from_secs(4);
/// Running requests on one model before a second copy elsewhere becomes attractive.
const REPLICA_THRESHOLD: usize = 4;
const SCORE_READY: f64 = 0.0;
const SCORE_LOADING: f64 = 1.0;
const SCORE_DRAINING: f64 = 3.0;
const SCORE_FITS: f64 = 2.0;
const SCORE_SWAP: f64 = 4.0;
const SCORE_BUSY_REPLICA: f64 = 2.5;
const PENALTY_PER_RUNNING: f64 = 0.35;
const PENALTY_PER_QUEUED: f64 = 1.0;
/// Share of total VRAM a node plans with (mirrors the scheduler budget).
const VRAM_BUDGET_PERCENT: u64 = 95;
const PERCENT: u64 = 100;
/// Score bonus for the node that last served a conversation and still has the model ready: its
/// prompt cache holds the conversation, so only the new turn needs prefill. Worth about four
/// running requests, or one and a half queued ones.
const SCORE_AFFINITY_BONUS: f64 = 1.5;
/// How long a conversation stays tied to the node that served it.
const AFFINITY_TTL: Duration = Duration::from_secs(15 * 60);
/// Conversations remembered for routing; the oldest are dropped beyond this.
const MAX_AFFINITY_ENTRIES: usize = 8192;
/// Characters of a plain-completion prompt that identify a conversation.
const PROMPT_KEY_CHARS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeHealth {
    Online,
    Offline,
    Unauthorized,
    Disabled,
    Pending,
}

/// A model available on a worker, as reported by its `/enif/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeModel {
    pub id: String,
    pub display_name: String,
    pub total_bytes: u64,
    pub estimated_vram_bytes: u64,
}

/// Live view of one worker for the UI and routing.
#[derive(Debug, Clone, Serialize)]
pub struct NodeView {
    pub name: String,
    pub url: String,
    pub enabled: bool,
    pub health: NodeHealth,
    pub error: Option<String>,
    pub latency_ms: Option<u64>,
    pub last_seen: Option<DateTime<Utc>>,
    pub hardware: Option<HardwareSnapshot>,
    pub slots: Vec<LoadedSlotInfo>,
    pub scheduler: SchedulerSnapshot,
    pub models: Vec<NodeModel>,
    /// Requests the master is currently forwarding to this node.
    pub forwarding: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converter_tools: Option<ConverterToolsStatus>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClusterView {
    pub accept_replicas: bool,
    pub allow_worker_registration: bool,
    pub replicate: HashMap<String, Vec<String>>,
    pub transfers: HashMap<String, String>,
    pub enabled: bool,
    pub serve_locally: bool,
    pub nodes: Vec<NodeView>,
}

/// Where a request should run.
#[derive(Debug, Clone, PartialEq)]
pub enum Route {
    Local,
    Node {
        name: String,
        url: String,
        api_key: Option<String>,
        model_id: String,
    },
}

/// Routing facts about one candidate (this server or a worker) for one model.
#[derive(Debug, Clone)]
pub struct Candidate {
    pub route: Route,
    pub phase: Option<ModelPhase>,
    pub running_on_model: usize,
    pub running_total: usize,
    pub queued: usize,
    pub fits: bool,
    pub latency_ms: u64,
    /// This node served the same conversation recently, so its prompt cache likely holds it.
    pub affinity: bool,
}

impl Candidate {
    pub fn score(&self) -> f64 {
        let bonus = if self.affinity && self.phase == Some(ModelPhase::Ready) {
            SCORE_AFFINITY_BONUS
        } else {
            0.0
        };
        self.load_score() - bonus
    }

    fn load_score(&self) -> f64 {
        let base = match self.phase {
            Some(ModelPhase::Ready) if self.running_on_model >= REPLICA_THRESHOLD => {
                SCORE_READY + SCORE_BUSY_REPLICA
            }
            Some(ModelPhase::Ready) => SCORE_READY,
            Some(ModelPhase::Loading) => SCORE_LOADING,
            Some(ModelPhase::Draining | ModelPhase::Unloading) => SCORE_DRAINING,
            None if self.fits => SCORE_FITS,
            None => SCORE_SWAP,
        };
        base + self.running_total as f64 * PENALTY_PER_RUNNING
            + self.queued as f64 * PENALTY_PER_QUEUED
    }
}

/// Picks the best candidate: lowest score, then lowest latency.
pub fn choose(candidates: &[Candidate]) -> Option<&Candidate> {
    candidates.iter().min_by(|a, b| {
        a.score()
            .total_cmp(&b.score())
            .then(a.latency_ms.cmp(&b.latency_ms))
    })
}

/// Identifies a conversation by what stays the same across its turns: the model, the tools, and
/// the messages up to and including the first user message (system prompt plus opening request).
/// Requests with the same key share a prompt prefix that a node's cache can reuse.
pub fn conversation_key(model: &str, body: &Value) -> Option<u64> {
    let mut hasher = std::hash::DefaultHasher::new();
    model.hash(&mut hasher);
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        let first_user = messages
            .iter()
            .position(|m| m.get("role").and_then(Value::as_str) == Some("user"))?;
        for message in &messages[..=first_user] {
            message.to_string().hash(&mut hasher);
        }
        body.get("tools").map(Value::to_string).hash(&mut hasher);
    } else {
        let prompt = body
            .get("prompt")
            .and_then(Value::as_str)
            .filter(|p| !p.is_empty())?;
        prompt
            .chars()
            .take(PROMPT_KEY_CHARS)
            .collect::<String>()
            .hash(&mut hasher);
    }
    Some(hasher.finish())
}

/// The node name of a route, `None` for this server.
fn route_node(route: &Route) -> Option<&str> {
    match route {
        Route::Local => None,
        Route::Node { name, .. } => Some(name),
    }
}

/// Facts about a model on a node, derived from its scheduler snapshot.
pub fn candidate_facts(
    scheduler: &SchedulerSnapshot,
    hardware: Option<&HardwareSnapshot>,
    model_id: &str,
    model_vram: u64,
) -> (Option<ModelPhase>, usize, usize, usize, bool) {
    let entry = scheduler.models.iter().find(|m| m.model_id == model_id);
    let running_total = scheduler.models.iter().map(|m| m.in_flight).sum();
    let queued = scheduler.queue.len();
    let used: u64 = scheduler.models.iter().map(|m| m.vram_bytes).sum();
    let budget = scheduler.vram_budget_bytes.or_else(|| {
        hardware
            .map(HardwareSnapshot::total_vram_bytes)
            .filter(|t| *t > 0)
            .map(|t| t / PERCENT * VRAM_BUDGET_PERCENT)
    });
    let active_slots = scheduler.models.iter().filter(|m| !m.cpu_only).count();
    let slots_free = active_slots < scheduler.max_loaded_models.max(1);
    let fits = slots_free && budget.is_none_or(|b| used.saturating_add(model_vram) <= b);
    (
        entry.map(|m| m.phase),
        entry.map_or(0, |m| m.in_flight),
        running_total,
        queued,
        fits,
    )
}

struct NodeState {
    view: NodeView,
    api_key: Option<String>,
}

/// Counts a request the master is forwarding to a node (and model) until dropped.
pub struct Forwarding {
    manager: Arc<ClusterInner>,
    node: String,
    model: String,
}

impl Drop for Forwarding {
    fn drop(&mut self) {
        if let Ok(mut map) = self.manager.forwarding.lock()
            && let Some(n) = map.get_mut(&self.node)
        {
            *n = n.saturating_sub(1);
            if *n == 0 {
                map.remove(&self.node);
            }
        }
        if let Ok(mut map) = self.manager.forwarding_by_model.lock() {
            let key = (self.node.clone(), self.model.clone());
            if let Some(n) = map.get_mut(&key) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    map.remove(&key);
                }
            }
        }
    }
}

struct ClusterInner {
    http: reqwest::Client,
    nodes: RwLock<HashMap<String, NodeState>>,
    forwarding: Mutex<HashMap<String, usize>>,
    forwarding_by_model: Mutex<HashMap<(String, String), usize>>,
    /// Conversation key → node that last served it (`None` = this server) and when.
    affinity: Mutex<HashMap<u64, (Option<String>, Instant)>>,
}

#[derive(Clone)]
pub struct ClusterManager {
    pub(crate) transfers: Arc<Mutex<HashMap<String, String>>>,
    pub(crate) receiving: Arc<tokio::sync::Mutex<()>>,
    inner: Arc<ClusterInner>,
}

impl Default for ClusterManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ClusterManager {
    pub fn new() -> Self {
        Self {
            transfers: Default::default(),
            receiving: Default::default(),
            inner: Arc::new(ClusterInner {
                http: reqwest::Client::builder()
                    .timeout(POLL_TIMEOUT)
                    .build()
                    .unwrap_or_else(|_| reqwest::Client::new()),
                nodes: RwLock::new(HashMap::new()),
                forwarding: Mutex::new(HashMap::new()),
                forwarding_by_model: Mutex::new(HashMap::new()),
                affinity: Mutex::new(HashMap::new()),
            }),
        }
    }

    /// Marks the candidates that recently served the conversation `key`.
    pub fn apply_affinity(&self, key: Option<u64>, candidates: &mut [Candidate]) {
        let Some(key) = key else { return };
        let Ok(map) = self.inner.affinity.lock() else {
            return;
        };
        let Some((node, at)) = map.get(&key) else {
            return;
        };
        if at.elapsed() > AFFINITY_TTL {
            return;
        }
        for c in candidates.iter_mut() {
            c.affinity = route_node(&c.route) == node.as_deref();
        }
    }

    /// Remembers which node served the conversation `key`.
    pub fn remember_affinity(&self, key: Option<u64>, route: &Route) {
        let Some(key) = key else { return };
        let Ok(mut map) = self.inner.affinity.lock() else {
            return;
        };
        if map.len() >= MAX_AFFINITY_ENTRIES {
            map.retain(|_, (_, at)| at.elapsed() <= AFFINITY_TTL);
            if map.len() >= MAX_AFFINITY_ENTRIES
                && let Some(oldest) = map.iter().min_by_key(|(_, (_, at))| *at).map(|(k, _)| *k)
            {
                map.remove(&oldest);
            }
        }
        map.insert(key, (route_node(route).map(str::to_string), Instant::now()));
    }

    /// Polls all configured workers forever (configuration is re-read every round).
    pub fn spawn_poller(
        &self,
        config: Arc<tokio::sync::RwLock<AppConfig>>,
    ) -> tokio::task::JoinHandle<()> {
        let this = self.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(POLL_INTERVAL);
            loop {
                tick.tick().await;
                let cluster = config.read().await.cluster.clone();
                this.sync_nodes(&cluster.nodes).await;
                if !cluster.enabled {
                    continue;
                }
                let polls = cluster
                    .nodes
                    .iter()
                    .filter(|n| n.enabled)
                    .map(|n| this.poll_node(n.clone()));
                futures_util::future::join_all(polls).await;
            }
        })
    }

    /// Adds, updates and removes node states to match the configuration.
    async fn sync_nodes(&self, configured: &[ClusterNode]) {
        let mut nodes = self.inner.nodes.write().await;
        nodes.retain(|name, _| configured.iter().any(|n| &n.name == name));
        for node in configured {
            let state = nodes.entry(node.name.clone()).or_insert_with(|| NodeState {
                view: NodeView {
                    name: node.name.clone(),
                    url: node.url.clone(),
                    enabled: node.enabled,
                    health: NodeHealth::Pending,
                    error: None,
                    latency_ms: None,
                    last_seen: None,
                    hardware: None,
                    slots: Vec::new(),
                    scheduler: SchedulerSnapshot::default(),
                    models: Vec::new(),
                    forwarding: 0,
                    converter_tools: None,
                },
                api_key: node.api_key.clone(),
            });
            state.view.url = node.url.clone();
            state.view.enabled = node.enabled;
            state.api_key = node.api_key.clone();
            if !node.enabled {
                state.view.health = NodeHealth::Disabled;
            }
        }
    }

    async fn poll_node(&self, node: ClusterNode) {
        let started = Instant::now();
        let result = fetch_node(&self.inner.http, &node.url, node.api_key.as_deref()).await;
        let mut nodes = self.inner.nodes.write().await;
        let Some(state) = nodes.get_mut(&node.name) else {
            return;
        };
        match result {
            Ok((status, models)) => {
                state.view.health = NodeHealth::Online;
                state.view.error = None;
                state.view.latency_ms =
                    Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
                state.view.last_seen = Some(Utc::now());
                state.view.hardware = Some(status.hardware);
                state.view.slots = status.slots;
                state.view.scheduler = status.scheduler;
                state.view.models = models;
                state.view.converter_tools = status.converter_tools;
            }
            Err(FetchError::Unauthorized) => {
                state.view.health = NodeHealth::Unauthorized;
                state.view.error = Some("The worker rejected the API key".into());
            }
            Err(FetchError::Other(msg)) => {
                if state.view.health != NodeHealth::Offline {
                    tracing::warn!("Cluster node '{}' is offline: {msg}", node.name);
                }
                state.view.health = NodeHealth::Offline;
                state.view.error = Some(msg);
            }
        }
    }

    /// Marks a node offline after a failed forward so the next request avoids it.
    pub async fn mark_failed(&self, name: &str, error: &str) {
        if let Some(state) = self.inner.nodes.write().await.get_mut(name) {
            state.view.health = NodeHealth::Offline;
            state.view.error = Some(error.to_string());
        }
    }

    pub async fn view(&self, cfg: &AppConfig) -> ClusterView {
        let forwarding = self
            .inner
            .forwarding
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default();
        let nodes = self.inner.nodes.read().await;
        let mut list: Vec<NodeView> = cfg
            .cluster
            .nodes
            .iter()
            .filter_map(|n| nodes.get(&n.name))
            .map(|s| {
                let mut v = s.view.clone();
                v.forwarding = forwarding.get(&v.name).copied().unwrap_or(0);
                v
            })
            .collect();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        ClusterView {
            accept_replicas: cfg.cluster.accept_replicas,
            allow_worker_registration: cfg.cluster.allow_worker_registration,
            replicate: cfg
                .cluster
                .nodes
                .iter()
                .map(|n| (n.name.clone(), n.replicate.clone()))
                .collect(),
            transfers: self.transfers.lock().map(|m| m.clone()).unwrap_or_default(),
            enabled: cfg.cluster.enabled,
            serve_locally: cfg.cluster.serve_locally,
            nodes: list,
        }
    }

    /// Returns `(base_url_without_trailing_slash, api_key)` for an online, enabled worker node.
    pub async fn node_target(&self, name: &str) -> Option<(String, Option<String>)> {
        let nodes = self.inner.nodes.read().await;
        let state = nodes.get(name)?;
        if !state.view.enabled || state.view.health != NodeHealth::Online {
            return None;
        }
        Some((
            state.view.url.trim_end_matches('/').to_string(),
            state.api_key.clone(),
        ))
    }

    /// Worker candidates for `model` (exact id, then case-insensitive id or display name).
    pub async fn node_candidates(&self, model: &str, exclude: &[String]) -> Vec<Candidate> {
        let forwarding = self
            .inner
            .forwarding
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default();
        let forwarding_by_model = self
            .inner
            .forwarding_by_model
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default();
        let nodes = self.inner.nodes.read().await;
        nodes
            .values()
            .filter(|s| s.view.enabled && s.view.health == NodeHealth::Online)
            .filter(|s| !exclude.contains(&s.view.name))
            .filter_map(|s| {
                let found = s.view.models.iter().find(|m| m.id == model).or_else(|| {
                    s.view.models.iter().find(|m| {
                        m.id.eq_ignore_ascii_case(model)
                            || m.display_name.eq_ignore_ascii_case(model)
                    })
                })?;
                let (phase, running_on_model, running_total, queued, fits) = candidate_facts(
                    &s.view.scheduler,
                    s.view.hardware.as_ref(),
                    &found.id,
                    found.estimated_vram_bytes,
                );
                let fwd_node = forwarding.get(&s.view.name).copied().unwrap_or(0);
                let fwd_model = forwarding_by_model
                    .get(&(s.view.name.clone(), found.id.clone()))
                    .copied()
                    .unwrap_or(0);
                Some(Candidate {
                    route: Route::Node {
                        name: s.view.name.clone(),
                        url: s.view.url.trim_end_matches('/').to_string(),
                        api_key: s.api_key.clone(),
                        model_id: found.id.clone(),
                    },
                    // The worker's own count includes our forwards once its next poll arrives;
                    // our count covers the ones sent since. Adding both would count them twice.
                    phase,
                    running_on_model: running_on_model.max(fwd_model),
                    running_total: running_total.max(fwd_node),
                    queued,
                    fits,
                    latency_ms: s.view.latency_ms.unwrap_or(u64::MAX),
                    affinity: false,
                })
            })
            .collect()
    }

    /// Distinct model ids offered by online workers, with the nodes that have them.
    pub async fn remote_models(&self) -> Vec<(String, Vec<String>)> {
        let nodes = self.inner.nodes.read().await;
        let mut map: std::collections::BTreeMap<String, Vec<String>> =
            std::collections::BTreeMap::new();
        for s in nodes
            .values()
            .filter(|s| s.view.enabled && s.view.health == NodeHealth::Online)
        {
            for m in &s.view.models {
                map.entry(m.id.clone())
                    .or_default()
                    .push(s.view.name.clone());
            }
        }
        map.into_iter().collect()
    }

    pub fn begin_forwarding(&self, node: &str, model: &str) -> Forwarding {
        if let Ok(mut map) = self.inner.forwarding.lock() {
            *map.entry(node.to_string()).or_insert(0) += 1;
        }
        if let Ok(mut map) = self.inner.forwarding_by_model.lock() {
            *map.entry((node.to_string(), model.to_string()))
                .or_insert(0) += 1;
        }
        Forwarding {
            manager: Arc::clone(&self.inner),
            node: node.to_string(),
            model: model.to_string(),
        }
    }

    /// One-off connection check used by the "Test" button before a node is added.
    pub async fn test_node(
        &self,
        url: &str,
        api_key: Option<&str>,
    ) -> Result<(EnifStatusResponse, Vec<NodeModel>), String> {
        fetch_node(&self.inner.http, url, api_key)
            .await
            .map_err(|e| match e {
                FetchError::Unauthorized => {
                    "The worker rejected the API key (create an Operator key on the worker)"
                        .to_string()
                }
                FetchError::Other(msg) => msg,
            })
    }
}

enum FetchError {
    Unauthorized,
    Other(String),
}

async fn fetch_node(
    http: &reqwest::Client,
    url: &str,
    api_key: Option<&str>,
) -> Result<(EnifStatusResponse, Vec<NodeModel>), FetchError> {
    let base = url.trim().trim_end_matches('/');
    let get = |path: &str| {
        let mut req = http.get(format!("{base}{path}"));
        if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
            req = req.bearer_auth(key);
        }
        req
    };
    let status_resp = get("/enif/status")
        .send()
        .await
        .map_err(|e| FetchError::Other(describe_send_error(&e)))?;
    if status_resp.status() == reqwest::StatusCode::UNAUTHORIZED
        || status_resp.status() == reqwest::StatusCode::FORBIDDEN
    {
        return Err(FetchError::Unauthorized);
    }
    if !status_resp.status().is_success() {
        return Err(FetchError::Other(format!(
            "status returned HTTP {}",
            status_resp.status()
        )));
    }
    let status: EnifStatusResponse = status_resp
        .json()
        .await
        .map_err(|e| FetchError::Other(format!("not an Enif server: {e}")))?;
    let models: Vec<NodeModel> = get("/enif/models")
        .send()
        .await
        .map_err(|e| FetchError::Other(format!("model list unreachable: {e}")))?
        .json()
        .await
        .map_err(|e| FetchError::Other(format!("invalid model list: {e}")))?;
    Ok((status, models))
}

/// Short, actionable reason for a failed connection (the raw error is logged at debug level).
pub(crate) fn describe_send_error(e: &reqwest::Error) -> String {
    tracing::debug!("cluster node request failed: {e:?}");
    if e.is_timeout() {
        "Timed out waiting for an answer".to_string()
    } else if e.is_connect() {
        "Cannot connect to this address".to_string()
    } else {
        format!("Request failed: {e}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use enif_runtime::ScheduledModel;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn cand(
        name: &str,
        phase: Option<ModelPhase>,
        on_model: usize,
        total: usize,
        queued: usize,
        fits: bool,
    ) -> Candidate {
        Candidate {
            route: Route::Node {
                name: name.into(),
                url: format!("http://{name}"),
                api_key: None,
                model_id: "m".into(),
            },
            phase,
            running_on_model: on_model,
            running_total: total,
            queued,
            fits,
            latency_ms: 5,
            affinity: false,
        }
    }

    fn name(c: Option<&Candidate>) -> String {
        match c.map(|c| &c.route) {
            Some(Route::Node { name, .. }) => name.clone(),
            Some(Route::Local) => "local".into(),
            None => "none".into(),
        }
    }

    #[test]
    fn loaded_model_wins_over_loading_or_swapping() {
        let c = [
            cand("swap", None, 0, 0, 0, false),
            cand("fits", None, 0, 0, 0, true),
            cand("loaded", Some(ModelPhase::Ready), 1, 1, 0, false),
        ];
        assert_eq!(name(choose(&c)), "loaded");
    }

    #[test]
    fn busy_model_spreads_to_a_node_that_can_load_it_without_eviction() {
        let c = [
            cand("busy", Some(ModelPhase::Ready), 6, 6, 0, false),
            cand("idle", None, 0, 0, 0, true),
        ];
        assert_eq!(name(choose(&c)), "idle");
    }

    #[test]
    fn queued_requests_steer_traffic_away() {
        let c = [
            cand("a", Some(ModelPhase::Ready), 1, 1, 3, false),
            cand("b", Some(ModelPhase::Ready), 1, 1, 0, false),
        ];
        assert_eq!(name(choose(&c)), "b");
    }

    #[test]
    fn fit_check_uses_budget_and_slot_count() {
        let snapshot = SchedulerSnapshot {
            models: vec![ScheduledModel {
                placement: Default::default(),
                model_id: "big".into(),
                phase: ModelPhase::Ready,
                in_flight: 2,
                vram_bytes: 20 * GIB,
                pinned: false,
                cpu_only: false,
            }],
            queue: Vec::new(),
            vram_budget_bytes: Some(22 * GIB),
            max_loaded_models: 4,
        };
        let (phase, on_model, total, _, fits) = candidate_facts(&snapshot, None, "small", GIB);
        assert_eq!((phase, on_model, total, fits), (None, 0, 2, true));
        let (_, _, _, _, fits) = candidate_facts(&snapshot, None, "other", 4 * GIB);
        assert!(!fits);
        let (phase, on_model, ..) = candidate_facts(&snapshot, None, "big", 20 * GIB);
        assert_eq!((phase, on_model), (Some(ModelPhase::Ready), 2));
    }

    #[test]
    fn follow_up_turns_share_a_conversation_key() {
        let turn1 = serde_json::json!({
            "messages": [
                { "role": "system", "content": "You are terse." },
                { "role": "user", "content": "Fix the bug in main.rs" }
            ],
            "tools": [{ "type": "function", "function": { "name": "read" } }]
        });
        let mut turn2 = turn1.clone();
        if let Some(messages) = turn2["messages"].as_array_mut() {
            messages.push(serde_json::json!({ "role": "assistant", "content": "Done." }));
            messages.push(serde_json::json!({ "role": "user", "content": "Thanks" }));
        }
        let other = serde_json::json!({
            "messages": [{ "role": "user", "content": "Something else" }]
        });
        let k1 = conversation_key("m", &turn1);
        assert!(k1.is_some());
        assert_eq!(k1, conversation_key("m", &turn2));
        assert_ne!(k1, conversation_key("m", &other));
        assert_ne!(k1, conversation_key("other-model", &turn1));
        assert_eq!(
            conversation_key("m", &serde_json::json!({ "input": "x" })),
            None
        );
    }

    #[test]
    fn conversation_sticks_to_its_node_unless_that_node_is_much_busier() {
        let manager = ClusterManager::new();
        let key = Some(42);
        let mut c = vec![
            cand("a", Some(ModelPhase::Ready), 1, 1, 0, false),
            cand("b", Some(ModelPhase::Ready), 0, 0, 0, false),
        ];
        assert_eq!(name(choose(&c)), "b");
        manager.remember_affinity(key, &c[0].route);
        manager.apply_affinity(key, &mut c);
        assert_eq!(
            name(choose(&c)),
            "a",
            "cache holder wins despite one more request"
        );

        let mut busy = vec![
            cand("a", Some(ModelPhase::Ready), 2, 2, 3, false),
            cand("b", Some(ModelPhase::Ready), 0, 0, 0, false),
        ];
        manager.apply_affinity(key, &mut busy);
        assert_eq!(name(choose(&busy)), "b", "a queue outweighs the cache");

        let mut unloaded = vec![
            cand("a", None, 0, 0, 0, true),
            cand("b", Some(ModelPhase::Ready), 0, 0, 0, false),
        ];
        manager.apply_affinity(key, &mut unloaded);
        assert_eq!(
            name(choose(&unloaded)),
            "b",
            "no bonus once the model is gone"
        );
    }

    #[test]
    fn cpu_only_models_do_not_consume_cluster_slots() {
        let snapshot = SchedulerSnapshot {
            models: vec![ScheduledModel {
                placement: Default::default(),
                model_id: "tts-cpu".into(),
                phase: ModelPhase::Ready,
                in_flight: 0,
                vram_bytes: 0,
                pinned: false,
                cpu_only: true,
            }],
            queue: Vec::new(),
            vram_budget_bytes: Some(24 * GIB),
            max_loaded_models: 1,
        };
        let (_, _, _, _, fits) = candidate_facts(&snapshot, None, "llm-a", 8 * GIB);
        assert!(
            fits,
            "cpu_only model must not count against max_loaded_models"
        );
    }

    #[tokio::test]
    async fn burst_forwarding_tracks_per_node_and_model() {
        let manager = ClusterManager::new();
        {
            let mut nodes = manager.inner.nodes.write().await;
            for name in ["w1", "w2"] {
                nodes.insert(
                    name.into(),
                    NodeState {
                        view: NodeView {
                            name: name.into(),
                            url: format!("http://{name}"),
                            enabled: true,
                            health: NodeHealth::Online,
                            error: None,
                            latency_ms: Some(5),
                            last_seen: Some(Utc::now()),
                            hardware: None,
                            slots: Vec::new(),
                            scheduler: SchedulerSnapshot {
                                models: vec![ScheduledModel {
                                    placement: Default::default(),
                                    model_id: "llama".into(),
                                    phase: ModelPhase::Ready,
                                    in_flight: 0,
                                    vram_bytes: 8 * GIB,
                                    pinned: false,
                                    cpu_only: false,
                                }],
                                queue: Vec::new(),
                                vram_budget_bytes: Some(24 * GIB),
                                max_loaded_models: 2,
                            },
                            models: vec![
                                NodeModel {
                                    id: "llama".into(),
                                    display_name: "llama".into(),
                                    total_bytes: 4 * GIB,
                                    estimated_vram_bytes: 4 * GIB,
                                },
                                NodeModel {
                                    id: "embed".into(),
                                    display_name: "embed".into(),
                                    total_bytes: GIB,
                                    estimated_vram_bytes: GIB,
                                },
                            ],
                            forwarding: 0,
                            converter_tools: None,
                        },
                        api_key: None,
                    },
                );
            }
        }
        let guards: Vec<_> = (0..4)
            .map(|_| manager.begin_forwarding("w1", "llama"))
            .collect();
        let llama_cands = manager.node_candidates("llama", &[]).await;
        let w1_llama = llama_cands
            .iter()
            .find(|c| route_node(&c.route) == Some("w1"))
            .unwrap();
        assert_eq!(w1_llama.running_on_model, 4);
        assert_eq!(w1_llama.running_total, 4);
        assert_eq!(
            name(choose(&llama_cands)),
            "w2",
            "burst steers llama away from busy w1"
        );

        let embed_cands = manager.node_candidates("embed", &[]).await;
        let w1_embed = embed_cands
            .iter()
            .find(|c| route_node(&c.route) == Some("w1"))
            .unwrap();
        assert_eq!(
            w1_embed.running_on_model, 0,
            "per-model count stays isolated"
        );
        assert_eq!(w1_embed.running_total, 4);

        drop(guards);
        let after = manager.node_candidates("llama", &[]).await;
        let w1_after = after
            .iter()
            .find(|c| route_node(&c.route) == Some("w1"))
            .unwrap();
        assert_eq!(w1_after.running_on_model, 0);
        assert_eq!(w1_after.running_total, 0);
        assert!(manager.inner.forwarding_by_model.lock().unwrap().is_empty());
    }
}
