//! Management layer shared by the desktop app, the headless `enif serve` and the web API.
//!
//! [`Controller`] owns the gateway lifecycle, model library, scheduler, downloads, runtime
//! installs and hardware telemetry, and publishes changes as [`ControlEvent`]s.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use enif_core::{
    AppConfig, BackendPreference, LoadPreset, LocalModel, ModelEngine, RuntimeChannel,
    ServerConfig, import_local_gguf, scan_model_directories, with_variants,
};
use enif_hf::{
    DownloadManager, DownloadStatus, DownloadTaskInfo, HfClient, HfGgufOption, HfRepoSearchResult,
    HfRepoSummary, HfSafetensorsRepoInfo, HfSearchDirection, HfSearchFormat, HfSearchSort,
};
use enif_hw::{HardwareMonitor, HardwareSnapshot};
use enif_runtime::{
    ConverterInstallStatus, ConverterToolKind, ConverterToolsStatus, LoadedSlotInfo, RuntimeBinary,
    RuntimeManager, SchedulerSnapshot, discover_all_runtimes, discover_converter_tools,
    discover_llama_tools, discover_runtime, discover_runtime_for,
    install_converter_tool as install_converter_bin, install_engine_runtime as install_engine_bin,
};
use serde::Serialize;
use tokio::sync::broadcast;
use uuid::Uuid;

use crate::auth::AuthService;
use crate::cluster::ClusterView;
use crate::converter::{ConvertJobStatus, Converter};
use crate::gateway::{RequestLogEntry, ServerState};
use crate::tuner::Tuner;
use crate::usage::UsageStore;
use crate::{ServerHandle, start_server};

const EVENT_CHANNEL_CAPACITY: usize = 256;
const TELEMETRY_INTERVAL: Duration = Duration::from_secs(2);
/// Per-process GPU memory is measured every this many telemetry ticks (it runs `nvidia-smi`).
const VRAM_MEASURE_EVERY_TICKS: u64 = 3;
/// Usage statistics are written to disk every this many telemetry ticks (one minute).
const USAGE_FLUSH_EVERY_TICKS: u64 = 30;
/// Directory below the data directory holding usage statistics.
const USAGE_DIR: &str = "usage";
/// GPU memory measured on earlier loads, reused for planning.
const LEARNED_VRAM_FILE: &str = "vram-learned.json";
const HF_SEARCH_LIMIT: usize = 20;
/// Lets the HTTP response that requested a gateway restart reach the client first.
const RESTART_DELAY: Duration = Duration::from_millis(300);

#[derive(Debug, Clone, Default, Serialize)]
pub struct GatewayStatus {
    pub running: bool,
    pub endpoint: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RuntimeInstallStatus {
    pub active: bool,
    #[serde(default)]
    pub engine: ModelEngine,
    pub backend: Option<BackendPreference>,
    pub downloaded: u64,
    pub total: u64,
    pub message: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum ControlEvent {
    Gateway(GatewayStatus),
    Hardware(Box<HardwareSnapshot>),
    Runtime(Option<RuntimeBinary>),
    Runtimes(HashMap<ModelEngine, RuntimeBinary>),
    RuntimeInstall(RuntimeInstallStatus),
    ConverterTools(ConverterToolsStatus),
    ConverterInstall(ConverterInstallStatus),
    Convert(ConvertJobStatus),
    Models(Vec<LocalModel>),
    Slots(Vec<LoadedSlotInfo>),
    Scheduler(SchedulerSnapshot),
    ModelLoadFinished {
        model_id: String,
        error: Option<String>,
    },
    Logs(Vec<RequestLogEntry>),
    Downloads(Vec<DownloadTaskInfo>),
    Cluster(ClusterView),
    ConfigChanged,
    Toast {
        message: String,
        is_error: bool,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct ControllerOptions {
    /// Write configuration changes to the config file.
    pub persist_config: bool,
}

impl Default for ControllerOptions {
    fn default() -> Self {
        Self {
            persist_config: true,
        }
    }
}

/// Everything a client needs to render the full UI in one request.
#[derive(Debug, Clone, Serialize)]
pub struct ControlSnapshot {
    pub version: &'static str,
    pub gateway: GatewayStatus,
    pub hardware: HardwareSnapshot,
    pub runtime: Option<RuntimeBinary>,
    pub runtimes: HashMap<ModelEngine, RuntimeBinary>,
    pub runtime_install: RuntimeInstallStatus,
    pub converter_tools: ConverterToolsStatus,
    pub converter_install: ConverterInstallStatus,
    pub convert: Option<ConvertJobStatus>,
    pub models: Vec<LocalModel>,
    pub slots: Vec<LoadedSlotInfo>,
    pub scheduler: SchedulerSnapshot,
    pub logs: Vec<RequestLogEntry>,
    pub downloads: Vec<DownloadTaskInfo>,
    pub cluster: ClusterView,
}

struct Inner {
    state: ServerState,
    hf: Mutex<HfClient>,
    downloads: DownloadManager,
    monitor: Arc<Mutex<HardwareMonitor>>,
    gateway: tokio::sync::Mutex<Option<ServerHandle>>,
    health_gateway: tokio::sync::Mutex<Option<ServerHandle>>,
    gateway_status: Mutex<GatewayStatus>,
    install: Mutex<RuntimeInstallStatus>,
    converter: Converter,
    converter_install: Mutex<ConverterInstallStatus>,
    events: broadcast::Sender<ControlEvent>,
    options: ControllerOptions,
    tuner: Tuner,
    /// `enif serve` flags: the server settings as applied and as read from the file. Saving
    /// keeps the file's values for fields that still hold a flag's value.
    command_line: Mutex<Option<(ServerConfig, ServerConfig)>>,
}

#[derive(Clone)]
pub struct Controller {
    inner: Arc<Inner>,
}

fn newly_resident(previous: &AppConfig, cfg: &AppConfig) -> Vec<String> {
    cfg.model_presets
        .iter()
        .filter_map(|(id, preset)| {
            let old = previous.preset_for(id);
            (preset.keep_loaded
                && preset.load_on_startup
                && !(old.keep_loaded && old.load_on_startup))
                .then(|| id.clone())
        })
        .collect()
}

fn resolve_health_port(
    enif_health_port: Option<&str>,
    port_health: Option<&str>,
    configured_port: u16,
    bound_port: u16,
) -> Option<u16> {
    let raw = enif_health_port
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| port_health.map(str::trim).filter(|s| !s.is_empty()))?;
    let port: u16 = raw.parse().ok()?;
    if port == 0 || port == configured_port || port == bound_port {
        return None;
    }
    Some(port)
}

fn resolve_health_port_from_env(configured_port: u16, bound_port: u16) -> Option<u16> {
    let enif_hp = std::env::var("ENIF_HEALTH_PORT").ok();
    let hp = std::env::var("PORT_HEALTH").ok();
    resolve_health_port(
        enif_hp.as_deref(),
        hp.as_deref(),
        configured_port,
        bound_port,
    )
}

#[cfg(test)]
#[test]
fn resolve_health_port_filters_invalid_zero_and_same_port() {
    assert_eq!(resolve_health_port(None, None, 1234, 1234), None);
    assert_eq!(resolve_health_port(Some("0"), None, 1234, 1234), None);
    assert_eq!(resolve_health_port(Some("abc"), None, 1234, 1234), None);
    assert_eq!(resolve_health_port(Some("1234"), None, 1234, 1234), None);
    assert_eq!(resolve_health_port(Some("4321"), None, 0, 4321), None);
    assert_eq!(
        resolve_health_port(None, Some("8081"), 1234, 1234),
        Some(8081)
    );
    assert_eq!(
        resolve_health_port(Some("9090"), Some("8081"), 1234, 1234),
        Some(9090)
    );
    assert_eq!(
        resolve_health_port(Some("  "), Some("8081"), 1234, 1234),
        Some(8081)
    );
}

#[cfg(test)]
#[test]
fn residency_loads_only_a_newly_pinned_startup_override() {
    let original = AppConfig::default();
    let mut cfg = original.clone();
    let mut speech = LoadPreset {
        keep_loaded: true,
        ..Default::default()
    };
    cfg.model_presets.insert("speech".into(), speech.clone());
    assert!(newly_resident(&original, &cfg).is_empty());
    speech.load_on_startup = true;
    cfg.model_presets.insert("speech".into(), speech);
    assert_eq!(newly_resident(&original, &cfg), vec!["speech"]);
    assert!(newly_resident(&cfg, &cfg).is_empty());
    assert!(newly_resident(&cfg, &original).is_empty());
}

impl Controller {
    /// Scans models and hardware. Call [`Controller::spawn_background_tasks`] inside a Tokio runtime next.
    pub fn new(config: AppConfig, auth: Arc<AuthService>, options: ControllerOptions) -> Self {
        let mut monitor = HardwareMonitor::new();
        let hardware = monitor.snapshot();
        let models = with_variants(
            scan_model_directories(&config.all_model_dirs()),
            &config.model_variants,
        );
        let hf = HfClient::new(config.hf_token.clone());
        let downloads = DownloadManager::new(hf.clone());
        let initial_hardware = hardware.clone();
        let mut state = ServerState::new(config, models, hardware, RuntimeManager::new(), auth);
        if options.persist_config {
            state
                .scheduler
                .open_profiles(enif_core::default_data_dir().join("scheduling.json"));
            state.usage = UsageStore::open(enif_core::default_data_dir().join(USAGE_DIR));
            state
                .runtime
                .set_learned_vram_store(enif_core::default_data_dir().join(LEARNED_VRAM_FILE));
            state
                .responses
                .set_store_path(enif_core::default_data_dir().join("responses-store.json"));
            if let Err(err) = state.auth.issue_local_token(&enif_core::default_data_dir()) {
                tracing::warn!("Cannot write the local admin token: {err}");
            }
        }
        state.usage.record_hardware(&initial_hardware);
        let monitor = Arc::new(Mutex::new(monitor));
        {
            let monitor = Arc::clone(&monitor);
            state.scheduler.set_hardware_probe(Arc::new(move || {
                monitor
                    .lock()
                    .map(|mut m| m.snapshot())
                    .unwrap_or_else(|_| enif_hw::detect_hardware())
            }));
        }
        let (events, _) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
        Self {
            inner: Arc::new(Inner {
                state,
                hf: Mutex::new(hf),
                downloads,
                monitor,
                gateway: tokio::sync::Mutex::new(None),
                health_gateway: tokio::sync::Mutex::new(None),
                gateway_status: Mutex::new(GatewayStatus::default()),
                install: Mutex::new(RuntimeInstallStatus::default()),
                converter: Converter::default(),
                converter_install: Mutex::new(ConverterInstallStatus::default()),
                events,
                options,
                tuner: Tuner::default(),
                command_line: Mutex::new(None),
            }),
        }
    }

    /// Records that `applied` server settings came from command-line flags replacing `file`, so
    /// saving the configuration does not make the flags permanent.
    pub fn set_command_line_overrides(&self, applied: ServerConfig, file: ServerConfig) {
        if let Ok(mut guard) = self.inner.command_line.lock() {
            *guard = Some((applied, file));
        }
    }

    pub fn tuner(&self) -> &Tuner {
        &self.inner.tuner
    }

    pub fn converter(&self) -> &Converter {
        &self.inner.converter
    }

    pub(crate) fn emit_convert(&self, status: ConvertJobStatus) {
        self.emit(ControlEvent::Convert(status));
    }

    pub async fn converter_tools(&self) -> ConverterToolsStatus {
        let cfg = self.config().await;
        let hw = self.state().hardware.read().await.clone();
        discover_converter_tools(&cfg, &hw)
    }

    pub fn converter_install_status(&self) -> ConverterInstallStatus {
        self.inner
            .converter_install
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    fn update_converter_install(&self, f: impl FnOnce(&mut ConverterInstallStatus)) {
        let snapshot = {
            let Ok(mut guard) = self.inner.converter_install.lock() else {
                return;
            };
            f(&mut guard);
            guard.clone()
        };
        self.emit(ControlEvent::ConverterInstall(snapshot));
    }

    /// Installs a `uv`-managed converter environment (`gguf_converter` or `mlx_converter`).
    /// Returns `Ok(true)` if started, `Ok(false)` if an install is already active, or `Err(msg)`
    /// if the platform does not support the requested tool.
    pub async fn install_converter_tool(&self, kind: ConverterToolKind) -> Result<bool, String> {
        if kind == ConverterToolKind::MlxConverter && !enif_runtime::is_mlx_supported() {
            return Err("MLX conversion requires Apple Silicon macOS".to_string());
        }
        {
            let Ok(mut guard) = self.inner.converter_install.lock() else {
                return Err("Converter install state lock poisoned".to_string());
            };
            if guard.active {
                return Ok(false);
            }
            *guard = ConverterInstallStatus {
                active: true,
                kind: Some(kind),
                message: "Starting…".to_string(),
                ..ConverterInstallStatus::default()
            };
            self.emit(ControlEvent::ConverterInstall(guard.clone()));
        }

        let cfg = self.config().await;
        let hw = self.state().hardware.read().await.clone();
        let llama_tag = discover_llama_tools(&cfg, &hw).llama_tag;
        let this = self.clone();
        tokio::spawn(async move {
            let progress = this.clone();
            let result = install_converter_bin(
                &cfg.runtime_dir,
                kind,
                llama_tag.as_deref(),
                move |downloaded, total, msg| {
                    progress.update_converter_install(|s| {
                        s.downloaded = downloaded;
                        s.total = total;
                        s.message = msg.to_string();
                    });
                },
            )
            .await;
            match result {
                Ok(status) => {
                    this.update_converter_install(|s| {
                        s.active = false;
                        s.message = format!(
                            "Installed converter tool {}",
                            status.version.as_deref().unwrap_or("latest")
                        );
                    });
                    let hw = this.state().hardware.read().await.clone();
                    let cfg = this.config().await;
                    this.emit(ControlEvent::ConverterTools(discover_converter_tools(
                        &cfg, &hw,
                    )));
                }
                Err(err) => {
                    let msg = err.to_string();
                    this.update_converter_install(|s| {
                        s.active = false;
                        s.error = Some(msg.clone());
                    });
                    this.toast(format!("Converter tool install failed: {msg}"), true);
                }
            }
        });
        Ok(true)
    }

    pub fn state(&self) -> &ServerState {
        &self.inner.state
    }

    pub fn auth(&self) -> &Arc<AuthService> {
        &self.inner.state.auth
    }

    pub fn subscribe(&self) -> broadcast::Receiver<ControlEvent> {
        self.inner.events.subscribe()
    }

    fn emit(&self, event: ControlEvent) {
        let _ = self.inner.events.send(event);
    }

    pub fn toast(&self, message: impl Into<String>, is_error: bool) {
        self.emit(ControlEvent::Toast {
            message: message.into(),
            is_error,
        });
    }

    /// Starts the idle reaper and the telemetry loop (hardware, slots, queue, logs, downloads).
    pub fn spawn_background_tasks(&self) {
        let state = self.state();
        state
            .scheduler
            .spawn_idle_reaper(Arc::clone(&state.idle_ttl_secs));
        state.cluster.spawn_poller(Arc::clone(&state.config));
        let this = self.clone();
        tokio::spawn(async move { this.telemetry_loop().await });
        tokio::spawn(crate::checks::run(self.clone()));
        tokio::spawn(crate::replication::run(self.clone()));
        let startup = self.clone();
        tokio::spawn(async move { startup.load_startup_models().await });
    }

    /// Loads models whose preset has `load_on_startup` enabled (pinned & smallest first so
    /// resident STT/embedding models claim their VRAM before heavier LLMs).
    async fn load_startup_models(self) {
        let cfg = self.config().await;
        let hw = self.state().hardware.read().await.clone();
        let models = self.state().models.read().await.clone();
        let mut to_load: Vec<(LocalModel, LoadPreset)> = models
            .into_iter()
            .filter_map(|m| {
                let preset = cfg.preset_for(&m.id);
                preset.load_on_startup.then_some((m, preset))
            })
            .collect();
        to_load.sort_by_key(|(m, p)| (!p.keep_loaded, m.total_bytes));
        let tasks = to_load.into_iter().filter_map(|(model, preset)| {
            if discover_runtime_for(model.engine, &cfg, &hw).is_none() {
                tracing::warn!(
                    "Skipping startup load of '{}': {} binary is not installed",
                    model.id,
                    model.engine.binary_name()
                );
                return None;
            }
            tracing::info!(
                "Loading startup model '{}' (engine={}, pinned={})",
                model.id,
                model.engine.short_name(),
                preset.keep_loaded
            );
            let this = self.clone();
            let model_id = model.id;
            Some(async move {
                if let Err(err) = this.load_model(&model_id, Some(preset)).await {
                    tracing::warn!("Startup load of '{}' failed: {err}", model_id);
                }
            })
        });
        futures_util::future::join_all(tasks).await;
    }

    async fn telemetry_loop(self) {
        let mut tick = tokio::time::interval(TELEMETRY_INTERVAL);
        let mut prev_completed = self.completed_downloads();
        let mut prev_log_head: Option<Uuid> = None;
        let mut prev_downloads_active = false;
        let mut vram_tick: u64 = 0;
        loop {
            tick.tick().await;
            let monitor = Arc::clone(&self.inner.monitor);
            if let Ok(Ok(snap)) = tokio::task::spawn_blocking(move || {
                monitor.lock().map(|mut m| m.snapshot()).map_err(|_| ())
            })
            .await
            {
                self.state().usage.record_hardware(&snap);
                *self.state().hardware.write().await = snap.clone();
                self.emit(ControlEvent::Hardware(Box::new(snap)));
            }
            vram_tick += 1;
            let config = self.config().await;
            let hardware = self.state().hardware.read().await.clone();
            self.state().scheduler.recover(&config, &hardware).await;
            if vram_tick.is_multiple_of(VRAM_MEASURE_EVERY_TICKS) {
                self.measure_slot_vram().await;
            }
            if vram_tick.is_multiple_of(USAGE_FLUSH_EVERY_TICKS) {
                self.flush_usage().await;
            }
            self.emit(ControlEvent::Slots(self.state().runtime.list_slots().await));
            self.emit(ControlEvent::Scheduler(self.state().scheduler.snapshot()));
            let cfg = self.config().await;
            if cfg.cluster.enabled || !cfg.cluster.nodes.is_empty() {
                self.emit(ControlEvent::Cluster(self.state().cluster.view(&cfg).await));
            }

            let logs = self.state().recent_logs();
            let head = logs.first().map(|l| l.id);
            if head != prev_log_head {
                prev_log_head = head;
                self.emit(ControlEvent::Logs(logs));
            }

            let downloads = self.inner.downloads.snapshot();
            let active = downloads.iter().any(|d| {
                matches!(
                    d.status,
                    DownloadStatus::Queued
                        | DownloadStatus::Downloading
                        | DownloadStatus::Verifying
                )
            });
            if active || prev_downloads_active {
                self.emit(ControlEvent::Downloads(downloads));
            }
            prev_downloads_active = active;

            let completed = self.completed_downloads();
            if completed > prev_completed {
                self.rescan_models().await;
            }
            prev_completed = completed;
        }
    }

    /// Reads how much GPU memory each model process really uses (NVIDIA driver, Linux DRM).
    async fn measure_slot_vram(&self) {
        let pids = self.state().runtime.slot_pids().await;
        if pids.is_empty() {
            return;
        }
        let nvidia = self
            .state()
            .hardware
            .read()
            .await
            .gpus
            .iter()
            .any(|g| g.vendor == enif_hw::GpuVendor::Nvidia);
        match tokio::task::spawn_blocking(move || enif_hw::process_memory(&pids, nvidia)).await {
            Ok(usage) => {
                self.state().runtime.set_measured_vram(&usage.totals).await;
                self.state()
                    .scheduler
                    .measure(&self.state().runtime.list_slots().await, &usage);
            }
            Err(err) => tracing::debug!("GPU memory measurement failed: {err}"),
        }
    }

    fn completed_downloads(&self) -> usize {
        self.inner
            .downloads
            .snapshot()
            .iter()
            .filter(|d| d.status == DownloadStatus::Completed)
            .count()
    }

    pub async fn config(&self) -> AppConfig {
        self.state().config.read().await.clone()
    }

    pub async fn snapshot(&self) -> ControlSnapshot {
        let cfg = self.config().await;
        let hardware = self.state().hardware.read().await.clone();
        let converter_tools = discover_converter_tools(&cfg, &hardware);
        ControlSnapshot {
            version: env!("CARGO_PKG_VERSION"),
            gateway: self.gateway_status(),
            runtime: discover_runtime(&cfg, &hardware),
            runtimes: discover_all_runtimes(&cfg, &hardware),
            hardware,
            runtime_install: self
                .inner
                .install
                .lock()
                .map(|s| s.clone())
                .unwrap_or_default(),
            converter_tools,
            converter_install: self.converter_install_status(),
            convert: self.converter().status(),
            models: self.state().models.read().await.clone(),
            slots: self.state().runtime.list_slots().await,
            scheduler: self.state().scheduler.snapshot(),
            logs: self.state().recent_logs(),
            downloads: self.inner.downloads.snapshot(),
            cluster: self.state().cluster.view(&cfg).await,
        }
    }

    pub fn gateway_status(&self) -> GatewayStatus {
        self.inner
            .gateway_status
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    fn set_gateway_status(&self, status: GatewayStatus) {
        if let Ok(mut guard) = self.inner.gateway_status.lock() {
            *guard = status.clone();
        }
        self.emit(ControlEvent::Gateway(status));
    }

    /// (Re)starts the HTTP gateway with `config` (or the current config) and returns its `/v1` URL.
    pub async fn start_gateway(&self, config: Option<AppConfig>) -> Result<String, String> {
        if let Some(cfg) = config {
            self.apply_config(cfg).await;
        }
        let cfg = self.config().await;
        let mut gateway = self.inner.gateway.lock().await;
        let mut health_gateway = self.inner.health_gateway.lock().await;
        if let Some(handle) = health_gateway.take() {
            handle.stop();
        }
        if let Some(handle) = gateway.take() {
            handle.stop();
        }
        let extra = cfg
            .web
            .enabled
            .then(|| crate::management_routes(self.clone()));
        match start_server(
            self.state().clone(),
            &cfg.server.host,
            cfg.server.port,
            cfg.server.cors_enabled,
            extra,
        )
        .await
        {
            Ok(handle) => {
                let bound_port = handle.bound_addr.port();
                let endpoint = format!("http://{}/v1", handle.bound_addr);
                *gateway = Some(handle);
                if let Some(health_port) = resolve_health_port_from_env(cfg.server.port, bound_port)
                {
                    match crate::start_health_server(
                        self.state().clone(),
                        &cfg.server.host,
                        health_port,
                    )
                    .await
                    {
                        Ok(h) => *health_gateway = Some(h),
                        Err(err) => {
                            tracing::warn!(
                                "Failed to bind companion health port {}:{health_port}: {err}",
                                cfg.server.host
                            );
                        }
                    }
                }
                self.set_gateway_status(GatewayStatus {
                    running: true,
                    endpoint: Some(endpoint.clone()),
                    error: None,
                });
                Ok(endpoint)
            }
            Err(err) => {
                let msg = err.to_string();
                self.set_gateway_status(GatewayStatus {
                    running: false,
                    endpoint: None,
                    error: Some(msg.clone()),
                });
                Err(msg)
            }
        }
    }

    /// Restarts the gateway shortly after returning, so a web client's request can complete.
    pub fn restart_gateway_soon(&self) {
        let this = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(RESTART_DELAY).await;
            if let Err(err) = this.start_gateway(None).await {
                tracing::error!("Gateway restart failed: {err}");
            }
        });
    }

    pub async fn stop_gateway(&self) {
        if let Some(handle) = self.inner.health_gateway.lock().await.take() {
            handle.stop();
        }
        if let Some(handle) = self.inner.gateway.lock().await.take() {
            handle.stop();
        }
        self.set_gateway_status(GatewayStatus::default());
    }

    /// Stops the gateway and all model processes.
    pub async fn shutdown(&self) {
        self.state().scheduler.close();
        self.stop_gateway().await;
        self.state().scheduler.unload_all().await;
        self.flush_usage().await;
    }

    /// Writes pending usage statistics to disk (file I/O off the async threads).
    pub async fn flush_usage(&self) {
        let usage = self.state().usage.clone();
        let scheduler = self.state().scheduler.clone();
        if let Err(err) = tokio::task::spawn_blocking(move || {
            if let Err(e) = scheduler.flush_profiles() {
                tracing::warn!("Cannot save scheduler profiles: {e}");
            }
            usage.flush()
        })
        .await
        {
            tracing::warn!("Saving usage statistics failed: {err}");
        }
    }

    async fn apply_config(&self, cfg: AppConfig) {
        if let Ok(mut guard) = self.inner.hf.lock() {
            *guard = guard.with_token(cfg.hf_token.clone());
        }
        self.inner.downloads.set_token(cfg.hf_token.clone());
        self.state()
            .idle_ttl_secs
            .store(cfg.server.idle_ttl_secs, Ordering::Relaxed);
        *self.state().config.write().await = cfg;
    }

    /// Applies and persists a new configuration (gateway address changes need [`Self::start_gateway`]).
    pub async fn update_config(&self, cfg: AppConfig) -> Result<(), String> {
        if self.inner.options.persist_config {
            let mut on_disk = cfg.clone();
            if let Some((applied, file)) =
                self.inner.command_line.lock().ok().and_then(|g| g.clone())
            {
                on_disk.server = cfg.server.without_overrides(&applied, &file);
            }
            on_disk.save().map_err(|e| e.to_string())?;
        }
        let previous = self.config().await;
        let dirs_changed = previous.all_model_dirs() != cfg.all_model_dirs();
        self.apply_config(cfg.clone()).await;
        let hw = self.state().hardware.read().await.clone();
        self.emit(ControlEvent::Runtime(discover_runtime(&cfg, &hw)));
        self.emit(ControlEvent::Runtimes(discover_all_runtimes(&cfg, &hw)));
        self.emit(ControlEvent::ConfigChanged);
        self.state().scheduler.configure(&cfg, &hw);
        // Include queued and starting models so a late startup cannot lose a pin.
        let snapshot = self.state().scheduler.snapshot();
        let ids = snapshot
            .models
            .iter()
            .map(|s| s.model_id.as_str())
            .chain(snapshot.queue.iter().map(|q| q.model_id.as_str()));
        for id in ids {
            let keep = cfg.preset_for(id).keep_loaded;
            if previous.preset_for(id).keep_loaded != keep {
                self.state().scheduler.set_pinned(id, keep);
            }
        }
        if dirs_changed {
            self.rescan_models().await;
        }
        for id in newly_resident(&previous, &cfg) {
            if !snapshot
                .models
                .iter()
                .any(|m| m.model_id == id && m.phase != enif_runtime::ModelPhase::Unloading)
                && !snapshot.queue.iter().any(|q| q.model_id == id)
            {
                self.load_model_in_background(id, None);
            }
        }
        Ok(())
    }

    /// Saves (`Some`) or resets (`None`) the load preset of one model.
    pub async fn set_model_preset(
        &self,
        model_id: &str,
        preset: Option<LoadPreset>,
    ) -> Result<(), String> {
        let mut cfg = self.config().await;
        match preset {
            Some(p) => {
                cfg.model_presets.insert(model_id.to_string(), p);
            }
            None => {
                cfg.model_presets.remove(model_id);
            }
        }
        self.update_config(cfg).await
    }

    pub async fn rescan_models(&self) -> Vec<LocalModel> {
        let cfg = self.config().await;
        let dirs = cfg.all_model_dirs();
        let scanned = tokio::task::spawn_blocking(move || scan_model_directories(&dirs))
            .await
            .unwrap_or_default();
        let models = with_variants(scanned, &cfg.model_variants);
        *self.state().models.write().await = models.clone();
        self.emit(ControlEvent::Models(models.clone()));
        models
    }

    /// Imports a `.gguf` from a path on the server (copied into the models dir, or linked in place).
    pub async fn import_model(&self, source: PathBuf, copy: bool) -> Result<LocalModel, String> {
        let cfg = self.config().await;
        let models_dir = cfg.models_dir.clone();
        let imported =
            tokio::task::spawn_blocking(move || import_local_gguf(&source, &models_dir, copy))
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
        if !copy
            && let Some(parent) = imported.path.parent()
            && !cfg.all_model_dirs().contains(&parent.to_path_buf())
        {
            let mut cfg = cfg;
            cfg.extra_model_dirs.push(parent.to_path_buf());
            self.update_config(cfg).await?;
        }
        self.rescan_models().await;
        Ok(imported)
    }

    /// Loads a model through the scheduler queue.
    pub async fn load_model(
        &self,
        model_id: &str,
        preset: Option<LoadPreset>,
    ) -> Result<LoadedSlotInfo, String> {
        let result = self.state().load_model(model_id, preset).await;
        self.emit(ControlEvent::Slots(self.state().runtime.list_slots().await));
        self.emit(ControlEvent::ModelLoadFinished {
            model_id: model_id.to_string(),
            error: result.as_ref().err().cloned(),
        });
        result
    }

    /// Starts a load in the background; the result arrives as [`ControlEvent::ModelLoadFinished`].
    pub fn load_model_in_background(&self, model_id: String, preset: Option<LoadPreset>) {
        let this = self.clone();
        tokio::spawn(async move {
            let _ = this.load_model(&model_id, preset).await;
        });
    }

    pub async fn unload_model(&self, model_id: &str) -> Result<(), String> {
        let result = self
            .state()
            .scheduler
            .unload(model_id)
            .await
            .map_err(|e| e.to_string());
        self.emit(ControlEvent::Slots(self.state().runtime.list_slots().await));
        result
    }

    pub async fn unload_all(&self) {
        self.state().scheduler.unload_all().await;
        self.emit(ControlEvent::Slots(Vec::new()));
    }

    pub fn clear_logs(&self) {
        self.state().clear_logs();
        self.emit(ControlEvent::Logs(Vec::new()));
    }

    pub(crate) fn hf_client(&self) -> HfClient {
        self.inner
            .hf
            .lock()
            .map(|c| c.clone())
            .unwrap_or_else(|_| HfClient::new(None))
    }

    pub async fn search_hf(&self, query: &str) -> Result<Vec<HfRepoSummary>, String> {
        self.hf_client()
            .search_gguf_models(query, HF_SEARCH_LIMIT)
            .await
            .map_err(|e| e.to_string())
    }

    pub async fn search_hf_detailed(
        &self,
        query: &str,
        format: HfSearchFormat,
        sort: HfSearchSort,
        direction: HfSearchDirection,
    ) -> Result<Vec<HfRepoSearchResult>, String> {
        self.hf_client()
            .search_models_detailed(query, format, sort, direction, HF_SEARCH_LIMIT)
            .await
            .map_err(|e| e.to_string())
    }

    pub async fn hf_files(&self, repo_id: &str) -> Result<Vec<HfGgufOption>, String> {
        self.hf_client()
            .list_gguf_files(repo_id)
            .await
            .map_err(|e| e.to_string())
    }

    pub async fn inspect_safetensors_repo(
        &self,
        repo_id: &str,
        revision: Option<&str>,
    ) -> Result<HfSafetensorsRepoInfo, String> {
        self.hf_client()
            .inspect_safetensors_repo(repo_id, revision)
            .await
            .map_err(|e| e.to_string())
    }

    pub fn downloads(&self) -> Vec<DownloadTaskInfo> {
        self.inner.downloads.snapshot()
    }

    fn emit_downloads(&self) {
        self.emit(ControlEvent::Downloads(self.inner.downloads.snapshot()));
    }

    pub async fn start_download(&self, option: HfGgufOption) -> Uuid {
        let models_dir = self.config().await.models_dir;
        let id = self.inner.downloads.start_download(option, models_dir);
        self.emit_downloads();
        id
    }

    pub fn pause_download(&self, id: Uuid) {
        self.inner.downloads.pause(id);
        self.emit_downloads();
    }

    pub fn resume_download(&self, id: Uuid) {
        self.inner.downloads.resume(id);
        self.emit_downloads();
    }

    pub fn cancel_download(&self, id: Uuid) {
        self.inner.downloads.cancel(id);
        self.emit_downloads();
    }

    pub fn clear_finished_downloads(&self) {
        self.inner.downloads.clear_finished();
        self.emit_downloads();
    }

    pub fn runtime_install_status(&self) -> RuntimeInstallStatus {
        self.inner
            .install
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    /// Switches `backend` back to the llama.cpp build that was active before the last install.
    pub async fn rollback_runtime(&self, backend: BackendPreference) -> Result<String, String> {
        self.rollback_engine_runtime(ModelEngine::LlamaCpp, backend)
            .await
    }

    /// Switches `engine` / `backend` back to the build that was active before the last install.
    pub async fn rollback_engine_runtime(
        &self,
        engine: ModelEngine,
        backend: BackendPreference,
    ) -> Result<String, String> {
        let cfg = self.config().await;
        let hw = self.state().hardware.read().await.clone();
        let resolved = hw.resolve_backend(match backend {
            BackendPreference::Auto => cfg.backend_preference,
            explicit => explicit,
        });
        let tag = enif_runtime::rollback_engine_runtime(engine, &cfg.runtime_dir, resolved)
            .map_err(|e| e.to_string())?;
        self.emit(ControlEvent::Runtime(discover_runtime(&cfg, &hw)));
        self.emit(ControlEvent::Runtimes(discover_all_runtimes(&cfg, &hw)));
        Ok(tag)
    }

    fn update_install(&self, f: impl FnOnce(&mut RuntimeInstallStatus)) {
        let snapshot = {
            let Ok(mut guard) = self.inner.install.lock() else {
                return;
            };
            f(&mut guard);
            guard.clone()
        };
        self.emit(ControlEvent::RuntimeInstall(snapshot));
    }

    /// Downloads and installs llama.cpp for `backend` in the background: `channel` (`Official` or
    /// `EnifFork`, defaulting to the configured channel), `build` (e.g. `b13171` or `enif-b1`),
    /// else the pinned build from the configuration, else the newest one. Returns `false` if an
    /// install is already running.
    pub async fn install_runtime(
        &self,
        backend: BackendPreference,
        channel: Option<RuntimeChannel>,
        build: Option<String>,
    ) -> bool {
        self.install_engine_runtime(ModelEngine::LlamaCpp, backend, channel, build)
            .await
    }

    /// Downloads and installs the runtime for `engine` (`llama.cpp`, `whisper.cpp`,
    /// `stable-diffusion.cpp`, or `ONNX Runtime`) in the background. Returns `false` if an
    /// install is already running.
    pub async fn install_engine_runtime(
        &self,
        engine: ModelEngine,
        backend: BackendPreference,
        channel: Option<RuntimeChannel>,
        build: Option<String>,
    ) -> bool {
        if self.runtime_install_status().active {
            return false;
        }
        let cfg = self.config().await;
        let hw = self.state().hardware.read().await.clone();
        let resolved = hw.resolve_backend(match backend {
            BackendPreference::Auto => cfg.backend_preference,
            explicit => explicit,
        });
        let channel = channel.unwrap_or(cfg.runtime_channel);
        self.update_install(|s| {
            *s = RuntimeInstallStatus {
                active: true,
                engine,
                backend: Some(resolved),
                message: "Starting…".to_string(),
                ..RuntimeInstallStatus::default()
            };
        });
        let this = self.clone();
        tokio::spawn(async move {
            let progress = this.clone();
            let build = if engine == ModelEngine::LlamaCpp {
                build.or_else(|| cfg.runtime_build.clone())
            } else {
                build
            };
            let result = install_engine_bin(
                engine,
                resolved,
                &cfg.runtime_dir,
                channel,
                build.as_deref(),
                move |downloaded, total, msg| {
                    progress.update_install(|s| {
                        s.downloaded = downloaded;
                        s.total = total;
                        s.message = msg.to_string();
                    });
                },
            )
            .await;
            match result {
                Ok(bin) => {
                    this.update_install(|s| {
                        s.active = false;
                        s.message = format!(
                            "Installed {} {}",
                            engine.label(),
                            bin.version.as_deref().unwrap_or("latest")
                        );
                    });
                    let hw = this.state().hardware.read().await.clone();
                    let cfg = this.config().await;
                    this.emit(ControlEvent::Runtime(discover_runtime(&cfg, &hw)));
                    this.emit(ControlEvent::Runtimes(discover_all_runtimes(&cfg, &hw)));
                    if engine == ModelEngine::LlamaCpp {
                        this.emit(ControlEvent::ConverterTools(discover_converter_tools(
                            &cfg, &hw,
                        )));
                    }
                }
                Err(err) => {
                    let msg = err.to_string();
                    this.update_install(|s| {
                        s.active = false;
                        s.error = Some(msg.clone());
                    });
                    this.toast(format!("{} install failed: {msg}", engine.label()), true);
                }
            }
        });
        true
    }
}
