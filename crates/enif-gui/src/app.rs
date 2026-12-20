use std::collections::HashMap;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, CursorIcon, Frame, Id, Layout, Margin, Order, Rect,
    RichText, ScrollArea, Sense, Stroke, StrokeKind, Ui, Vec2, pos2, vec2,
};
use enif_core::{
    AppConfig, ConversionKind, ImatrixConfig, LocalModel, MlxQuantConfig, ModelEngine,
    QuantPlanEstimate, QuantRecipe, SafetensorsOutType, SafetensorsSource, format_bytes,
};
use enif_hf::{
    DownloadStatus, DownloadTaskInfo, HfGgufOption, HfRepoSearchResult, HfRepoSummary,
    HfSafetensorsRepoInfo, HfSearchDirection, HfSearchFormat, HfSearchSort,
};
use enif_hw::HardwareSnapshot;
use enif_runtime::{
    ConverterInstallStatus, ConverterToolsStatus, LoadedSlotInfo, RuntimeBinary, SlotStatus,
};
use enif_server::RequestLogEntry;
use enif_server::converter::{ConvertJobStatus, ConvertRequest};

use crate::backend::{BackendBridge, BackendCommand, BackendEvent};
use crate::frame;
use crate::theme::{
    self, alpha, apply_palette, icon_font, install_theme, metrics, mono_font, p, regular_font,
    semibold_font, type_scale,
};
use crate::views;
use crate::widgets::{
    Btn, IconKind, Pill, button, draw_enif_emblem, draw_icon, icon_button, paint_progress,
    paint_text_fit, status_dot, text_galley,
};

const TITLEBAR_HEIGHT: f32 = 44.0;
const CAPTION_BTN_WIDTH: f32 = 46.0;
const CAPTION_BTN_COUNT: f32 = 3.0;
const RAIL_WIDTH: f32 = 212.0;
const RAIL_WIDTH_COMPACT: f32 = 64.0;
/// Window width below which the navigation rail collapses to icons.
const COMPACT_BREAKPOINT: f32 = 1180.0;
const TOAST_SECS: u64 = 6;
const TOAST_MAX_W: f32 = 440.0;
/// Win11 close-button red (hover) as specified by the Fluent caption guidelines.
const CLOSE_RED: Color32 = Color32::from_rgb(0xC4, 0x2B, 0x1C);
const REPAINT_IDLE_MS: u64 = 400;
const REPAINT_STREAM_MS: u64 = 33;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NavTab {
    Server,
    Models,
    Presets,
    Hardware,
    Playground,
    Statistics,
    Providers,
    Routing,
    Cluster,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelsSubTab {
    Local,
    Discover,
    Downloads,
    Convert,
    Tune,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnippetLang {
    Curl,
    Python,
    JavaScript,
}

#[derive(Debug, Clone)]
pub struct PlaygroundMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct Toast {
    pub message: String,
    pub is_error: bool,
    pub created_at: Instant,
}

pub struct EnifApp {
    pub bridge: Option<BackendBridge>,
    pub custom_chrome: bool,
    pub dark: bool,
    pub config: AppConfig,
    pub management: views::management::Management,
    pub nav: NavTab,
    pub models_subtab: ModelsSubTab,

    // Server & runtime live state
    pub server_running: bool,
    pub server_endpoint: String,
    pub server_error: Option<String>,
    pub hardware: HardwareSnapshot,
    pub runtime_binary: Option<RuntimeBinary>,
    pub runtimes: HashMap<ModelEngine, RuntimeBinary>,
    pub runtime_install_progress: Option<(ModelEngine, u64, u64, String)>,
    pub pending_load_after_install: Option<String>,
    pub local_models: Vec<LocalModel>,
    pub slots: Vec<LoadedSlotInfo>,
    pub request_logs: Vec<RequestLogEntry>,
    pub scheduler: enif_runtime::SchedulerSnapshot,

    // UI selection & input state
    pub quick_load_model_id: Option<String>,
    pub show_api_key: bool,
    pub show_server_settings: bool,
    pub snippet_lang: SnippetLang,
    pub log_filter: String,
    pub selected_log_id: Option<uuid::Uuid>,
    pub local_model_filter: String,
    pub selected_preset_target: Option<String>,

    // Hugging Face Discover state
    pub hf_query: String,
    pub hf_format: HfSearchFormat,
    pub hf_sort: HfSearchSort,
    pub hf_direction: HfSearchDirection,
    pub hf_searching: bool,
    pub hf_error: Option<String>,
    pub hf_results: Vec<HfRepoSummary>,
    pub hf_detailed_results: Vec<HfRepoSearchResult>,
    pub hf_selected_repo: Option<String>,
    pub hf_loading_files: bool,
    pub hf_selected_files: Vec<HfGgufOption>,
    pub downloads: Vec<DownloadTaskInfo>,

    // Model Converter state
    pub converter_tools: Option<ConverterToolsStatus>,
    pub converter_install: ConverterInstallStatus,
    pub convert_job: Option<ConvertJobStatus>,
    pub convert_mode: ConversionKind,
    pub convert_model_id: String,
    pub convert_source_local: bool,
    pub convert_hf_repo: String,
    pub convert_hf_revision: String,
    pub convert_local_dir: String,
    pub convert_out_type: SafetensorsOutType,
    pub convert_quantize_after: bool,
    pub convert_recipe: QuantRecipe,
    pub convert_quant: String,
    pub convert_imatrix: bool,
    pub convert_calibration_file: String,
    pub convert_mlx_bits: u8,
    pub convert_mlx_group_size: u32,
    pub convert_output_name: String,
    pub convert_delete_source: bool,
    pub convert_keep_intermediate: bool,
    pub convert_keep_source: bool,
    pub convert_allow_requantize: bool,
    pub convert_hf_info: Option<HfSafetensorsRepoInfo>,
    pub convert_hf_error: Option<String>,
    pub convert_hf_loading: bool,
    pub convert_plan: Option<QuantPlanEstimate>,
    pub convert_plan_error: Option<String>,

    // Secondary Playground state
    pub playground_model: Option<String>,
    pub playground_system_prompt: String,
    pub playground_temperature: f32,
    pub playground_max_tokens: u32,
    pub playground_input: String,
    pub playground_documents: String,
    pub playground_image: Option<Vec<u8>>,
    pub playground_messages: Vec<PlaygroundMessage>,
    pub playground_streaming: bool,
    pub playground_last_metrics: Option<(Option<u64>, Option<f64>)>,

    // Toast notification
    pub toast: Option<Toast>,

    // Auto-tune state
    pub tune_status: Option<enif_server::tuner::TuneStatus>,
    pub tune_model_id: Option<String>,

    // Runtime build pin draft (synced with config.runtime_build)
    pub runtime_build_draft: String,

    // System tray minimize state
    pub minimize_to_tray: bool,
    pub tray_quitting: bool,

    // In-app updater state
    pub available_update: Option<enif_update::Candidate>,
    pub update_checking: bool,
    pub update_installing: bool,
    pub update_ready_to_close: bool,
    /// egui's in-process clipboard holds the paste primer (see `clipboard`).
    pub(crate) clipboard_primed: bool,

    /// Visible size of the workspace canvas (excluding padding), updated every frame.
    pub canvas_size: Vec2,
}

impl EnifApp {
    pub fn new_live(cc: &eframe::CreationContext<'_>) -> Self {
        install_theme(&cc.egui_ctx);
        let dark = !matches!(cc.egui_ctx.system_theme(), Some(egui::Theme::Light));
        apply_palette(&cc.egui_ctx, dark);

        let ctx_for_repaint = cc.egui_ctx.clone();
        let custom_chrome = frame::install(cc, dark, move || {
            ctx_for_repaint.request_repaint();
        });

        let config = AppConfig::load_or_default();
        let prefs = crate::tray::load_prefs();
        let ctx_for_tray = cc.egui_ctx.clone();
        crate::tray::install(cc, prefs.minimize_to_tray, move || {
            ctx_for_tray.request_repaint();
        });
        let runtime_build_draft = config.runtime_build.clone().unwrap_or_default();
        let hardware = enif_hw::detect_hardware();
        let endpoint = config.server.api_v1_url();
        let bridge = BackendBridge::spawn(config.clone());

        Self {
            bridge: Some(bridge),
            management: Default::default(),
            custom_chrome,
            dark,
            config,
            nav: NavTab::Server,
            models_subtab: ModelsSubTab::Local,
            server_running: false,
            server_endpoint: endpoint,
            server_error: None,
            hardware,
            runtime_binary: None,
            runtimes: HashMap::new(),
            runtime_install_progress: None,
            pending_load_after_install: None,
            local_models: Vec::new(),
            slots: Vec::new(),
            request_logs: Vec::new(),
            scheduler: enif_runtime::SchedulerSnapshot::default(),
            quick_load_model_id: None,
            show_api_key: false,
            show_server_settings: false,
            snippet_lang: SnippetLang::Curl,
            log_filter: String::new(),
            selected_log_id: None,
            local_model_filter: String::new(),
            selected_preset_target: None,
            hf_query: String::new(),
            hf_format: HfSearchFormat::Gguf,
            hf_sort: HfSearchSort::Downloads,
            hf_direction: HfSearchDirection::Desc,
            hf_searching: false,
            hf_error: None,
            hf_results: Vec::new(),
            hf_detailed_results: Vec::new(),
            hf_selected_repo: None,
            hf_loading_files: false,
            hf_selected_files: Vec::new(),
            downloads: Vec::new(),
            converter_tools: None,
            converter_install: ConverterInstallStatus::default(),
            convert_job: None,
            convert_mode: ConversionKind::QuantizeGguf,
            convert_model_id: String::new(),
            convert_source_local: false,
            convert_hf_repo: String::new(),
            convert_hf_revision: String::new(),
            convert_local_dir: String::new(),
            convert_out_type: SafetensorsOutType::Q8_0,
            convert_quantize_after: true,
            convert_recipe: QuantRecipe::FitServer,
            convert_quant: "Q4_K_M".to_string(),
            convert_imatrix: false,
            convert_calibration_file: String::new(),
            convert_mlx_bits: 4,
            convert_mlx_group_size: 64,
            convert_output_name: String::new(),
            convert_delete_source: false,
            convert_keep_intermediate: false,
            convert_keep_source: false,
            convert_allow_requantize: false,
            convert_hf_info: None,
            convert_hf_error: None,
            convert_hf_loading: false,
            convert_plan: None,
            convert_plan_error: None,
            playground_model: None,
            playground_system_prompt: "You are a concise, helpful assistant.".into(),
            playground_temperature: 0.7,
            playground_max_tokens: 512,
            playground_input: String::new(),
            playground_documents: "Fresh fruit\nA railway station".into(),
            playground_image: None,
            playground_messages: Vec::new(),
            playground_streaming: false,
            playground_last_metrics: None,
            toast: None,
            tune_status: None,
            tune_model_id: None,
            runtime_build_draft,
            minimize_to_tray: prefs.minimize_to_tray,
            tray_quitting: false,
            available_update: None,
            update_checking: false,
            update_installing: false,
            update_ready_to_close: false,
            clipboard_primed: false,
            canvas_size: Vec2::ZERO,
        }
    }

    pub fn active_endpoint_v1(&self) -> String {
        if !self.server_endpoint.is_empty() {
            self.server_endpoint.clone()
        } else {
            self.config.server.api_v1_url()
        }
    }

    pub fn send(&self, cmd: BackendCommand) {
        if let Some(bridge) = &self.bridge {
            bridge.send(cmd);
        }
    }

    pub fn save_config(&self) {
        self.send(BackendCommand::UpdateConfig(self.config.clone()));
    }

    pub fn save_and_restart_server(&mut self) {
        self.save_config();
        self.server_error = None;
        self.send(BackendCommand::StartServer(self.config.clone()));
    }

    pub fn set_dark(&mut self, ctx: &egui::Context, dark: bool) {
        self.dark = dark;
        apply_palette(ctx, dark);
        frame::set_dark(dark);
    }

    pub fn runtime_for(&self, engine: ModelEngine) -> Option<&RuntimeBinary> {
        self.runtimes.get(&engine).or_else(|| {
            (engine == ModelEngine::LlamaCpp).then_some(self.runtime_binary.as_ref())?
        })
    }

    /// Triggers one-click installation of the recommended runtime binary for `engine`.
    pub fn start_auto_install_engine(&mut self, engine: ModelEngine) {
        if self.runtime_install_progress.is_some() {
            return;
        }
        let backend = self
            .hardware
            .resolve_backend(self.config.backend_preference);
        self.runtime_install_progress = Some((
            engine,
            0,
            0,
            format!(
                "Downloading {} runtime ({})…",
                engine.label(),
                backend.short_name().to_uppercase()
            ),
        ));
        self.send(BackendCommand::InstallRuntime { engine, backend });
    }

    /// Triggers one-click installation of the recommended `llama.cpp` runtime binary.
    pub fn start_auto_install_runtime(&mut self) {
        self.start_auto_install_engine(ModelEngine::LlamaCpp);
    }

    /// Loads a model, or seamlessly auto-installs the matching engine runtime first and loads it
    /// immediately upon completion if that runtime isn't installed yet.
    pub fn load_model_by_id(&mut self, model_id: &str) {
        let Some(model) = self.local_models.iter().find(|m| m.id == model_id).cloned() else {
            self.push_toast(format!("Model '{model_id}' not found"), true);
            return;
        };

        if self.runtime_for(model.engine).is_none() {
            let backend = self
                .hardware
                .resolve_backend(self.config.backend_preference);
            self.pending_load_after_install = Some(model.id.clone());
            self.start_auto_install_engine(model.engine);
            self.push_toast(
                format!(
                    "Installing {} ({}) — {} loads automatically when it's ready",
                    model.engine.label(),
                    backend.short_name().to_uppercase(),
                    model.display_name
                ),
                false,
            );
            return;
        }

        let preset = self.config.preset_for(&model.id);
        self.push_toast(format!("Loading {}…", model.display_name), false);
        self.send(BackendCommand::LoadModel {
            model_id: model.id,
            preset: Box::new(preset),
        });
    }

    pub fn trigger_hf_search_detailed(&mut self) {
        self.hf_searching = true;
        self.hf_error = None;
        self.send(BackendCommand::SearchHfDetailed {
            query: self.hf_query.clone(),
            format: self.hf_format,
            sort: self.hf_sort,
            direction: self.hf_direction,
            limit: 20,
        });
    }

    pub fn has_active_convert(&self) -> bool {
        self.convert_job
            .as_ref()
            .is_some_and(|j| !j.phase.is_terminal())
    }

    pub fn has_active_tune(&self) -> bool {
        self.tune_status
            .as_ref()
            .is_some_and(|s| s.phase == enif_server::tuner::TunePhase::Running)
    }

    pub fn open_tune_for_model(&mut self, model_id: &str) {
        self.tune_model_id = Some(model_id.to_string());
        self.nav = NavTab::Models;
        self.models_subtab = ModelsSubTab::Tune;
    }

    pub fn build_convert_request(&self) -> Option<ConvertRequest> {
        let output_name = {
            let trimmed = self.convert_output_name.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        };
        let calibration_file = {
            let trimmed = self.convert_calibration_file.trim();
            (!trimmed.is_empty()).then(|| std::path::PathBuf::from(trimmed))
        };
        let imatrix = ImatrixConfig {
            enabled: self.convert_imatrix,
            calibration_text: None,
            calibration_file,
            chunks: None,
            ctx_size: None,
        };
        let quant = (self.convert_recipe != QuantRecipe::FitServer
            && !self.convert_quant.trim().is_empty())
        .then(|| self.convert_quant.trim().to_string());

        match self.convert_mode {
            ConversionKind::QuantizeGguf => {
                let model_id = self.convert_model_id.trim();
                if model_id.is_empty() {
                    return None;
                }
                Some(ConvertRequest {
                    kind: ConversionKind::QuantizeGguf,
                    model_id: Some(model_id.to_string()),
                    source: None,
                    out_type: self.convert_out_type,
                    quantize_after: false,
                    recipe: self.convert_recipe,
                    quant,
                    tensor_type_rules: Vec::new(),
                    imatrix,
                    mlx: MlxQuantConfig::default(),
                    threads: None,
                    allow_requantize: self.convert_allow_requantize,
                    delete_source: self.convert_delete_source,
                    keep_intermediate: false,
                    keep_source_download: false,
                    output_name,
                })
            }
            ConversionKind::SafetensorsToGguf | ConversionKind::SafetensorsToMlx => {
                let source = if self.convert_source_local {
                    let dir = self.convert_local_dir.trim();
                    if dir.is_empty() {
                        return None;
                    }
                    SafetensorsSource::LocalDir {
                        path: std::path::PathBuf::from(dir),
                    }
                } else {
                    let repo = self.convert_hf_repo.trim();
                    if repo.is_empty() {
                        return None;
                    }
                    let rev = self.convert_hf_revision.trim();
                    SafetensorsSource::HuggingFace {
                        repo_id: repo.to_string(),
                        revision: (!rev.is_empty()).then(|| rev.to_string()),
                    }
                };
                Some(ConvertRequest {
                    kind: self.convert_mode,
                    model_id: None,
                    source: Some(source),
                    out_type: self.convert_out_type,
                    quantize_after: self.convert_mode == ConversionKind::SafetensorsToGguf
                        && self.convert_quantize_after,
                    recipe: self.convert_recipe,
                    quant,
                    tensor_type_rules: Vec::new(),
                    imatrix,
                    mlx: MlxQuantConfig {
                        bits: self.convert_mlx_bits,
                        group_size: self.convert_mlx_group_size,
                        dtype: None,
                        ..Default::default()
                    },
                    threads: None,
                    allow_requantize: self.convert_allow_requantize,
                    delete_source: false,
                    keep_intermediate: self.convert_keep_intermediate,
                    keep_source_download: self.convert_keep_source,
                    output_name,
                })
            }
        }
    }

    pub fn open_convert_for_model(&mut self, model_id: String) {
        self.convert_mode = ConversionKind::QuantizeGguf;
        self.convert_model_id = model_id;
        self.convert_plan = None;
        self.convert_plan_error = None;
        self.models_subtab = ModelsSubTab::Convert;
    }

    pub fn open_convert_for_hf(&mut self, repo_id: String) {
        self.convert_mode = ConversionKind::SafetensorsToGguf;
        self.convert_source_local = false;
        self.convert_hf_repo = repo_id.clone();
        self.convert_hf_revision.clear();
        self.convert_hf_info = None;
        self.convert_hf_error = None;
        self.convert_hf_loading = true;
        self.convert_plan = None;
        self.convert_plan_error = None;
        self.models_subtab = ModelsSubTab::Convert;
        self.send(BackendCommand::InspectConvertHf {
            repo: repo_id,
            revision: None,
        });
    }

    pub fn select_hf_repo(&mut self, repo_id: String) {
        self.hf_selected_repo = Some(repo_id.clone());
        self.hf_loading_files = true;
        self.hf_selected_files.clear();
        self.send(BackendCommand::FetchHfFiles(repo_id));
    }

    pub fn push_toast(&mut self, message: impl Into<String>, is_error: bool) {
        self.toast = Some(Toast {
            message: message.into(),
            is_error,
            created_at: Instant::now(),
        });
    }

    /// Ready models in GPU model slots (CPU-only ONNX slots take none).
    pub fn ready_slot_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.status == SlotStatus::Ready && !s.is_cpu_only())
            .count()
    }

    pub fn active_download_count(&self) -> usize {
        self.downloads
            .iter()
            .filter(|d| {
                matches!(
                    d.status,
                    DownloadStatus::Queued
                        | DownloadStatus::Downloading
                        | DownloadStatus::Verifying
                )
            })
            .count()
    }

    fn poll_backend(&mut self) {
        let events = self
            .bridge
            .as_ref()
            .map(BackendBridge::drain_events)
            .unwrap_or_default();

        for ev in events {
            match ev {
                BackendEvent::ServerStarted { endpoint } => {
                    self.server_running = true;
                    self.server_endpoint = endpoint;
                    self.server_error = None;
                }
                BackendEvent::ServerStopped => {
                    self.server_running = false;
                }
                BackendEvent::ServerError(err) => {
                    self.server_running = false;
                    self.server_error = Some(err.clone());
                    self.push_toast(format!("Server error: {err}"), true);
                }
                BackendEvent::HardwareUpdated(hw) => {
                    self.hardware = *hw;
                }
                BackendEvent::RuntimeDiscovered(bin) => {
                    self.runtime_binary = bin.clone();
                    if let Some(b) = bin {
                        self.runtimes.insert(ModelEngine::LlamaCpp, b);
                    } else {
                        self.runtimes.remove(&ModelEngine::LlamaCpp);
                    }
                }
                BackendEvent::RuntimesDiscovered(map) => {
                    self.runtime_binary = map.get(&ModelEngine::LlamaCpp).cloned();
                    self.runtimes = map;
                }
                BackendEvent::RuntimeInstallProgress {
                    engine,
                    downloaded,
                    total,
                    message,
                } => {
                    self.runtime_install_progress = Some((engine, downloaded, total, message));
                }
                BackendEvent::RuntimeInstalled { engine, result } => {
                    self.runtime_install_progress = None;
                    match result {
                        Ok(bin) => {
                            let ver = bin.version.as_deref().unwrap_or("latest").to_string();
                            let backend_name = bin.backend.short_name().to_uppercase();
                            if engine == ModelEngine::LlamaCpp {
                                self.runtime_binary = Some(bin.clone());
                            }
                            self.runtimes.insert(engine, bin);
                            if let Some(pending_id) = self.pending_load_after_install.take() {
                                self.push_toast(
                                    format!(
                                        "Installed {} {ver} ({backend_name}) — loading model…",
                                        engine.label()
                                    ),
                                    false,
                                );
                                self.load_model_by_id(&pending_id);
                            } else {
                                self.push_toast(
                                    format!("Installed {} {ver} ({backend_name})", engine.label()),
                                    false,
                                );
                            }
                        }
                        Err(err) => {
                            self.pending_load_after_install = None;
                            self.push_toast(
                                format!("{} install failed: {err}", engine.label()),
                                true,
                            );
                        }
                    }
                }
                BackendEvent::LocalModelsUpdated(models) => {
                    if self.quick_load_model_id.is_none()
                        && let Some(first) = models.first()
                    {
                        self.quick_load_model_id = Some(first.id.clone());
                    }
                    self.local_models = models;
                }
                BackendEvent::SlotsUpdated(slots) => {
                    if self.playground_model.is_none()
                        && let Some(first) = slots.first()
                    {
                        self.playground_model = Some(first.model_id.clone());
                    }
                    self.slots = slots;
                }
                BackendEvent::ModelLoadFinished { model_id, result } => match result {
                    Ok(()) => self.push_toast(format!("Loaded '{model_id}' into VRAM"), false),
                    Err(err) => self.push_toast(format!("Load '{model_id}' failed: {err}"), true),
                },
                BackendEvent::SchedulerUpdated(snapshot) => {
                    self.scheduler = snapshot;
                }
                BackendEvent::Statistics(report, history) => {
                    self.management.stats = Some(report);
                    self.management.history = history;
                }
                BackendEvent::Cluster(view) => self.management.cluster = Some(view),
                BackendEvent::ConfigUpdated(cfg) => {
                    // Settings changed elsewhere (web UI, auto-tune, API): adopt them so the
                    // next save from this window does not write an old copy back.
                    if self.config.runtime_build != cfg.runtime_build {
                        self.runtime_build_draft = cfg.runtime_build.clone().unwrap_or_default();
                    }
                    self.config = *cfg;
                }
                BackendEvent::RequestLogsUpdated(logs) => {
                    self.request_logs = logs;
                }
                BackendEvent::HfSearchDetailedResults(res) => {
                    self.hf_searching = false;
                    match res {
                        Ok(list) => {
                            self.hf_results = list.iter().map(|r| r.repo.clone()).collect();
                            self.hf_detailed_results = list;
                            self.hf_error = None;
                        }
                        Err(err) => {
                            self.hf_error = Some(err);
                        }
                    }
                }
                BackendEvent::HfRepoFiles { repo_id, result } => {
                    if self.hf_selected_repo.as_deref() == Some(repo_id.as_str()) {
                        self.hf_loading_files = false;
                        match result {
                            Ok(files) => self.hf_selected_files = files,
                            Err(err) => self.hf_error = Some(err),
                        }
                    }
                }
                BackendEvent::DownloadsUpdated(list) => {
                    self.downloads = list;
                }
                BackendEvent::ConverterToolsUpdated(tools) => {
                    self.converter_tools = Some(*tools);
                }
                BackendEvent::ConverterInstallUpdated(status) => {
                    self.converter_install = status;
                }
                BackendEvent::ConvertJobUpdated(job) => {
                    self.convert_job = job;
                }
                BackendEvent::ConvertHfInspected(res) => {
                    self.convert_hf_loading = false;
                    match res {
                        Ok(info) => {
                            self.convert_hf_info = Some(info);
                            self.convert_hf_error = None;
                        }
                        Err(err) => {
                            self.convert_hf_info = None;
                            self.convert_hf_error = Some(err);
                        }
                    }
                }
                BackendEvent::ConvertPlanEstimated(res) => match res {
                    Ok(plan) => {
                        self.convert_plan = Some(plan);
                        self.convert_plan_error = None;
                    }
                    Err(err) => {
                        self.convert_plan = None;
                        self.convert_plan_error = Some(err);
                    }
                },
                BackendEvent::TuneUpdated(status) => {
                    self.tune_status = status;
                }
                BackendEvent::PlaygroundImage(data) => self.playground_image = Some(data),
                BackendEvent::PlaygroundDelta(delta) => {
                    if let Some(last) = self.playground_messages.last_mut()
                        && last.role == "assistant"
                    {
                        last.content.push_str(&delta);
                    }
                }
                BackendEvent::PlaygroundFinished {
                    ttft_ms,
                    tokens_per_sec,
                    error,
                } => {
                    self.playground_streaming = false;
                    self.playground_last_metrics = Some((ttft_ms, tokens_per_sec));
                    if let Some(err) = error {
                        if let Some(last) = self.playground_messages.last_mut()
                            && last.role == "assistant"
                            && last.content.is_empty()
                        {
                            last.content = format!("[Error: {err}]");
                        }
                        self.push_toast(err, true);
                    }
                }
                BackendEvent::Toast { message, is_error } => {
                    self.push_toast(message, is_error);
                }
                BackendEvent::AppUpdateChecked { force, result } => {
                    self.update_checking = false;
                    match result {
                        Ok(crate::update::UpdateCheckOutcome::Available(c)) => {
                            let ver = c.version.to_string();
                            self.available_update = Some(c);
                            if force {
                                self.push_toast(format!("Enif {ver} is available"), false);
                            }
                        }
                        Ok(crate::update::UpdateCheckOutcome::UpToDate) => {
                            if force {
                                self.push_toast(
                                    format!(
                                        "Enif {} is up to date ({} channel)",
                                        env!("CARGO_PKG_VERSION"),
                                        crate::update::effective_channel().label()
                                    ),
                                    false,
                                );
                            }
                        }
                        Ok(crate::update::UpdateCheckOutcome::Disabled(why)) => {
                            if force {
                                self.push_toast(why, false);
                            }
                        }
                        Ok(crate::update::UpdateCheckOutcome::Skipped) => {}
                        Err(err) => {
                            if force {
                                self.push_toast(format!("Update check failed: {err}"), true);
                            }
                        }
                    }
                }
                BackendEvent::AppUpdateInstallFinished(res) => {
                    self.update_installing = false;
                    match res {
                        Ok(()) => {
                            self.update_ready_to_close = true;
                        }
                        Err(err) => {
                            self.push_toast(err, true);
                        }
                    }
                }
            }
        }

        if let Some(toast) = &self.toast
            && toast.created_at.elapsed() > Duration::from_secs(TOAST_SECS)
        {
            self.toast = None;
        }
    }

    pub fn draw_ui(&mut self, ui: &mut egui::Ui) {
        let pal = p();
        let window_w = ui.ctx().content_rect().width();
        let compact_rail = window_w < COMPACT_BREAKPOINT;
        let rail_w = if compact_rail {
            RAIL_WIDTH_COMPACT
        } else {
            RAIL_WIDTH
        };

        egui::Panel::top("enif_titlebar")
            .exact_size(TITLEBAR_HEIGHT)
            .frame(Frame::NONE.fill(pal.chrome))
            .show(ui, |ui| {
                self.draw_titlebar(ui, rail_w);
            });

        egui::Panel::left("enif_nav_rail")
            .exact_size(rail_w)
            .resizable(false)
            .frame(Frame::NONE.fill(pal.chrome))
            .show(ui, |ui| {
                self.draw_nav_rail(ui, compact_rail);
            });

        egui::CentralPanel::default()
            .frame(Frame::NONE.fill(pal.canvas))
            .show(ui, |ui| {
                let full = ui.max_rect();
                // Soft inner corner where the canvas meets the chrome (top-left), for a
                // "sheet on desk" layering.
                ui.painter().line_segment(
                    [full.left_top(), full.right_top()],
                    Stroke::new(1.0, pal.line_soft),
                );
                ui.painter().line_segment(
                    [full.left_top(), full.left_bottom()],
                    Stroke::new(1.0, pal.line_soft),
                );

                self.canvas_size = vec2(
                    full.width() - metrics::CANVAS_PAD * 2.0,
                    full.height() - metrics::CANVAS_PAD * 2.0,
                );
                ScrollArea::vertical()
                    .id_salt(("enif_canvas", self.nav))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        Frame::NONE
                            .inner_margin(Margin::same(metrics::CANVAS_PAD as i8))
                            .show(ui, |ui| {
                                ui.set_width(self.canvas_size.x);
                                ui.spacing_mut().item_spacing = vec2(8.0, 0.0);
                                if self.available_update.is_some() {
                                    self.draw_app_update_banner(ui);
                                    ui.add_space(metrics::GAP);
                                }
                                if self.runtime_binary.is_none() && self.nav != NavTab::Hardware {
                                    self.draw_runtime_onboarding_banner(ui);
                                    ui.add_space(metrics::GAP);
                                }
                                match self.nav {
                                    NavTab::Server => views::server::draw(self, ui),
                                    NavTab::Models => views::models::draw(self, ui),
                                    NavTab::Presets => views::hardware::draw_presets(self, ui),
                                    NavTab::Hardware => views::hardware::draw(self, ui),
                                    NavTab::Playground => views::playground::draw(self, ui),
                                    _ => views::management::draw(self, ui),
                                }
                            });
                    });
            });

        self.draw_toast(ui.ctx());
    }

    /// Height consumed by top banners (incl. gap) on the current page.
    pub fn banner_height(&self) -> f32 {
        let mut h = 0.0;
        if self.available_update.is_some() {
            h += 54.0 + metrics::GAP;
        }
        if self.runtime_binary.is_none() && self.nav != NavTab::Hardware {
            h += BANNER_H + metrics::GAP;
        }
        h
    }

    fn draw_app_update_banner(&mut self, ui: &mut Ui) {
        let Some(candidate) = self.available_update.clone() else {
            return;
        };
        let pal = p();
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 54.0), Sense::hover());
        let painter = ui.painter().clone();
        painter.rect(
            rect,
            CornerRadius::same(metrics::PANEL_RADIUS),
            pal.surface,
            Stroke::new(1.0, alpha(pal.green, 0.42)),
            StrokeKind::Inside,
        );
        draw_icon(
            &painter,
            pos2(rect.left() + 26.0, rect.center().y),
            16.0,
            IconKind::Download,
            pal.green,
        );
        let installed = crate::update::is_installed_copy();
        let title = if self.update_installing {
            format!("Downloading & verifying Enif {}…", candidate.version)
        } else {
            format!("Enif {} is available", candidate.version)
        };
        let subtitle = if self.update_installing {
            "Checking SHA256SUMS.txt before launching the silent installer."
        } else if installed {
            "Verified against SHA256SUMS.txt · installs silently and restarts Enif."
        } else {
            "Download the latest release package from GitHub."
        };
        painter.text(
            pos2(rect.left() + 48.0, rect.center().y - 8.0),
            Align2::LEFT_CENTER,
            title,
            semibold_font(type_scale::BODY),
            pal.text,
        );
        painter.text(
            pos2(rect.left() + 48.0, rect.center().y + 10.0),
            Align2::LEFT_CENTER,
            subtitle,
            regular_font(type_scale::CAPTION),
            pal.text_2,
        );

        let act_rect = Rect::from_min_max(
            pos2(rect.right() - 280.0, rect.top()),
            pos2(rect.right() - 12.0, rect.bottom()),
        );
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(act_rect)
                .layout(Layout::right_to_left(Align::Center)),
        );
        child.spacing_mut().item_spacing.x = 6.0;
        if icon_button(&mut child, IconKind::Close, "Dismiss update notice", 26.0).clicked()
            && !self.update_installing
        {
            self.available_update = None;
        }
        if !self.update_installing {
            if installed {
                if button(
                    &mut child,
                    Btn::Primary,
                    Some(IconKind::Download),
                    "Install & restart",
                )
                .clicked()
                {
                    self.update_installing = true;
                    self.send(BackendCommand::InstallAppUpdate(candidate.clone()));
                }
            } else if button(
                &mut child,
                Btn::Primary,
                Some(IconKind::Download),
                "Open release",
            )
            .clicked()
            {
                crate::update::open_release_url(&candidate.release_url);
            }
        }
    }

    fn draw_runtime_onboarding_banner(&mut self, ui: &mut Ui) {
        let pal = p();
        let resolved = self
            .hardware
            .resolve_backend(self.config.backend_preference);
        let backend = resolved.short_name().to_uppercase();
        let gpu_label = self
            .hardware
            .primary_gpu()
            .map(|g| g.name.clone())
            .unwrap_or_else(|| "CPU".to_string());

        let (rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), BANNER_H), Sense::hover());
        let painter = ui.painter().clone();
        painter.rect(
            rect,
            CornerRadius::same(metrics::PANEL_RADIUS),
            pal.surface,
            Stroke::new(1.0, alpha(pal.accent, 0.38)),
            StrokeKind::Inside,
        );
        // Soft accent wash fading in from the left edge.
        let wash_w = 340.0_f32.min(rect.width());
        let mut mesh = egui::Mesh::default();
        let wr = Rect::from_min_size(rect.min + vec2(1.0, 1.0), vec2(wash_w, rect.height() - 2.0));
        let c0 = alpha(pal.accent, if pal.dark { 0.10 } else { 0.08 });
        mesh.colored_vertex(wr.left_top(), c0);
        mesh.colored_vertex(wr.right_top(), Color32::TRANSPARENT);
        mesh.colored_vertex(wr.left_bottom(), c0);
        mesh.colored_vertex(wr.right_bottom(), Color32::TRANSPARENT);
        mesh.add_triangle(0, 1, 2);
        mesh.add_triangle(1, 3, 2);
        painter.add(egui::Shape::mesh(mesh));

        let tile =
            Rect::from_center_size(pos2(rect.left() + 38.0, rect.center().y), vec2(40.0, 40.0));
        painter.rect_filled(tile, CornerRadius::same(10), pal.accent_soft);
        let installing = self.runtime_install_progress.clone();
        draw_icon(
            &painter,
            tile.center(),
            18.0,
            if installing.is_some() {
                IconKind::Download
            } else {
                IconKind::Zap
            },
            pal.accent,
        );

        let text_left = tile.right() + 16.0;
        let actions_w = if installing.is_some() { 320.0 } else { 330.0 };
        let text_w = (rect.right() - 20.0 - actions_w - text_left).max(200.0);

        let (title, sub) = match &installing {
            Some((_, _, _, msg)) => (
                msg.clone(),
                format!(
                    "Enif loads your model automatically as soon as the {backend} runtime is ready."
                ),
            ),
            None => (
                "Install the inference runtime to start serving".to_string(),
                format!(
                    "Detected {gpu_label} — the {backend} build of llama.cpp is recommended. One click, no compiling."
                ),
            ),
        };
        paint_text_fit(
            &painter,
            pos2(text_left, rect.center().y - 9.0),
            Align2::LEFT_CENTER,
            &title,
            semibold_font(type_scale::BODY + 1.0),
            pal.text,
            text_w,
        );
        paint_text_fit(
            &painter,
            pos2(text_left, rect.center().y + 11.0),
            Align2::LEFT_CENTER,
            &sub,
            regular_font(type_scale::LABEL),
            pal.text_2,
            text_w,
        );

        let actions = Rect::from_min_max(
            pos2(rect.right() - 20.0 - actions_w, rect.top()),
            pos2(rect.right() - 20.0, rect.bottom()),
        );
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(actions)
                .layout(Layout::right_to_left(Align::Center)),
        );
        match installing {
            Some((_, done, total, _)) => {
                let frac = (total > 0).then(|| (done as f32 / total as f32).clamp(0.0, 1.0));
                let label = if total > 0 {
                    format!(
                        "{:.0}%  ·  {} / {}",
                        frac.unwrap_or(0.0) * 100.0,
                        format_bytes(done),
                        format_bytes(total)
                    )
                } else {
                    "Connecting…".to_string()
                };
                child.vertical(|ui| {
                    ui.set_width(actions_w);
                    ui.label(
                        RichText::new(label)
                            .font(mono_font(type_scale::CAPTION))
                            .color(pal.text_2),
                    );
                    ui.add_space(6.0);
                    let (bar, _) = ui.allocate_exact_size(vec2(actions_w, 6.0), Sense::hover());
                    paint_progress(ui, bar, frac, pal.accent, pal.line_soft);
                });
            }
            None => {
                child.spacing_mut().item_spacing.x = 8.0;
                if button(
                    &mut child,
                    Btn::Primary,
                    Some(IconKind::Download),
                    &format!("Install {backend} runtime"),
                )
                .clicked()
                {
                    self.start_auto_install_runtime();
                }
                if button(&mut child, Btn::Ghost, None, "Choose backend").clicked() {
                    self.nav = NavTab::Hardware;
                }
            }
        }
    }

    fn draw_titlebar(&mut self, ui: &mut Ui, rail_w: f32) {
        let pal = p();
        let full = ui.max_rect();
        let ppp = ui.ctx().pixels_per_point();
        let focused = ui.ctx().input(|i| i.viewport().focused.unwrap_or(true));
        let compact = rail_w < RAIL_WIDTH;

        let show_caption = self.custom_chrome || frame::is_custom_frame_active();
        let buttons_left = if show_caption {
            full.right() - CAPTION_BTN_WIDTH * CAPTION_BTN_COUNT
        } else {
            full.right()
        };
        let mut interactive_spans: Vec<(f32, f32)> = Vec::new();
        let painter = ui.painter().clone();
        let dim = |c: Color32| if focused { c } else { alpha(c, 0.55) };

        // Brand: emblem + wordmark, centered over the rail when compact.
        let live = self.server_running;
        if compact {
            draw_enif_emblem(
                &painter,
                pos2(full.left() + rail_w / 2.0, full.center().y),
                9.0,
                live,
            );
        } else {
            draw_enif_emblem(
                &painter,
                pos2(full.left() + 26.0, full.center().y),
                9.0,
                live,
            );
            painter.text(
                pos2(full.left() + 44.0, full.center().y),
                Align2::LEFT_CENTER,
                "Enif",
                semibold_font(type_scale::TITLE),
                dim(pal.text),
            );
        }

        // Server status capsule aligned with the canvas content column.
        let capsule_left = full.left() + rail_w + metrics::CANVAS_PAD;
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(Rect::from_min_max(
                    pos2(capsule_left, full.top()),
                    pos2(buttons_left - 12.0, full.bottom()),
                ))
                .layout(Layout::left_to_right(Align::Center)),
        );
        let time = ui.input(|i| i.time);
        let host_port = format!("{}:{}", self.config.server.host, self.config.server.port);
        let (status_txt, status_col) = if self.server_running {
            ("Serving", pal.green)
        } else if self.server_error.is_some() {
            ("Error", pal.red)
        } else {
            ("Stopped", pal.text_3)
        };
        let status_g = text_galley(
            &child,
            status_txt,
            semibold_font(type_scale::LABEL),
            dim(pal.text),
        );
        let host_g = text_galley(
            &child,
            &host_port,
            mono_font(type_scale::CAPTION),
            pal.text_3,
        );
        let btn_label = if self.server_running {
            "Stop"
        } else {
            "Start server"
        };
        let btn_g = text_galley(
            &child,
            btn_label,
            semibold_font(type_scale::LABEL - 0.5),
            pal.text,
        );
        let left_w = 14.0 + 10.0 + status_g.size().x + 8.0 + host_g.size().x + 12.0;
        let btn_w = 14.0 + 6.0 + btn_g.size().x + 20.0;
        let cap_h = 30.0;
        let (cap_rect, _) =
            child.allocate_exact_size(vec2(left_w + btn_w + 4.0, cap_h), Sense::hover());
        painter.rect(
            cap_rect,
            CornerRadius::same(15),
            pal.input,
            Stroke::new(1.0, pal.line),
            StrokeKind::Inside,
        );
        let dot_c = pos2(cap_rect.left() + 15.0, cap_rect.center().y);
        status_dot(
            &painter,
            dot_c,
            status_col,
            self.server_running.then_some(time),
        );
        if self.server_running {
            ui.ctx().request_repaint_after(Duration::from_millis(50));
        }
        let sx = dot_c.x + 10.0;
        painter.galley(
            pos2(sx, cap_rect.center().y - status_g.size().y / 2.0),
            status_g.clone(),
            dim(pal.text),
        );
        painter.galley(
            pos2(
                sx + status_g.size().x + 8.0,
                cap_rect.center().y - host_g.size().y / 2.0,
            ),
            host_g,
            pal.text_3,
        );
        let btn_rect = Rect::from_min_max(
            pos2(cap_rect.left() + left_w, cap_rect.top() + 3.0),
            pos2(cap_rect.right() - 3.0, cap_rect.bottom() - 3.0),
        );
        let btn_resp = ui
            .interact(btn_rect, Id::unique("enif_server_toggle"), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand)
            .on_hover_text(if self.server_running {
                "Stop the local API server"
            } else {
                "Start the local API server"
            });
        let (bfill, bfg) = if self.server_running {
            (
                if btn_resp.hovered() {
                    alpha(pal.red, 0.18)
                } else {
                    pal.raised
                },
                if btn_resp.hovered() {
                    pal.red
                } else {
                    pal.text
                },
            )
        } else {
            (
                if btn_resp.hovered() {
                    pal.accent_fill_hover
                } else {
                    pal.accent_fill
                },
                pal.on_accent,
            )
        };
        painter.rect_filled(btn_rect, CornerRadius::same(12), bfill);
        let bx = btn_rect.left() + 10.0;
        draw_icon(
            &painter,
            pos2(bx + 7.0, btn_rect.center().y),
            10.0,
            if self.server_running {
                IconKind::Stop
            } else {
                IconKind::Play
            },
            bfg,
        );
        painter.text(
            pos2(bx + 20.0, btn_rect.center().y),
            Align2::LEFT_CENTER,
            btn_label,
            semibold_font(type_scale::LABEL - 0.5),
            bfg,
        );
        interactive_spans.push((btn_rect.left() * ppp, btn_rect.right() * ppp));
        if btn_resp.clicked() {
            if self.server_running {
                self.send(BackendCommand::StopServer);
            } else {
                self.server_error = None;
                self.send(BackendCommand::StartServer(self.config.clone()));
            }
        }

        // Right cluster: theme toggle + live VRAM / RAM meters.
        let mut right = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(Rect::from_min_max(
                    pos2(cap_rect.right() + 16.0, full.top()),
                    pos2(buttons_left - 10.0, full.bottom()),
                ))
                .layout(Layout::right_to_left(Align::Center)),
        );
        right.spacing_mut().item_spacing.x = 18.0;
        let theme_resp = icon_button(
            &mut right,
            if self.dark {
                IconKind::Sun
            } else {
                IconKind::Moon
            },
            if self.dark {
                "Switch to light theme"
            } else {
                "Switch to dark theme"
            },
            30.0,
        );
        interactive_spans.push((theme_resp.rect.left() * ppp, theme_resp.rect.right() * ppp));
        if theme_resp.clicked() {
            let dark = !self.dark;
            self.set_dark(ui.ctx(), dark);
        }

        let meter_w = if compact { 140.0 } else { 150.0 };
        let ram_total = self.hardware.ram_total_bytes.max(1);
        let ram_used = self.hardware.ram_used_bytes;
        titlebar_meter(
            &mut right,
            "RAM",
            &format!("{} / {}", gib(ram_used), gib(ram_total)),
            ram_used as f32 / ram_total as f32,
            meter_w,
        );
        let vram_total = self.hardware.total_vram_bytes();
        if vram_total > 0 {
            let vram_used = self.hardware.used_vram_bytes();
            titlebar_meter(
                &mut right,
                "VRAM",
                &format!("{} / {}", gib(vram_used), gib(vram_total)),
                vram_used as f32 / vram_total as f32,
                meter_w,
            );
        }

        if show_caption {
            let max_left = buttons_left + CAPTION_BTN_WIDTH;
            let max_right = buttons_left + 2.0 * CAPTION_BTN_WIDTH;
            frame::set_caption(&frame::CaptionGeometry {
                height: TITLEBAR_HEIGHT * ppp,
                interactive_spans,
                buttons_left: buttons_left * ppp,
                max_button: (max_left * ppp, max_right * ppp),
            });
            self.draw_caption_buttons(
                ui,
                Rect::from_min_max(pos2(buttons_left, full.top()), full.right_bottom()),
            );
        }
    }

    /// Windows 11 caption buttons: Segoe Fluent Icons glyphs, Fluent hover/pressed washes,
    /// red close, inactive-window dimming and native `HTMAXBUTTON` Snap Layouts state.
    fn draw_caption_buttons(&self, ui: &mut Ui, rect: Rect) {
        let pal = p();
        let ctx = ui.ctx().clone();
        let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
        let focused = ctx.input(|i| i.viewport().focused.unwrap_or(true));
        let glyph_col = if focused { pal.text } else { pal.text_3 };
        let has_icons = theme::has_icon_font(&ctx);
        let (max_hover, max_pressed) = frame::max_button_state();
        let painter = ui.painter_at(rect);

        for (i, kind) in ["min", "max", "close"].into_iter().enumerate() {
            let r = Rect::from_min_size(
                pos2(rect.left() + CAPTION_BTN_WIDTH * i as f32, rect.top()),
                vec2(CAPTION_BTN_WIDTH, rect.height()),
            );
            let (hovered, pressed, clicked) = if kind == "max" && frame::is_custom_frame_active() {
                (max_hover, max_pressed, false)
            } else {
                let resp = ui.interact(r, Id::unique(("enif_caption", kind)), Sense::click());
                (
                    resp.hovered(),
                    resp.is_pointer_button_down_on(),
                    resp.clicked(),
                )
            };

            let (fill, fg) = match (kind, hovered, pressed) {
                ("close", true, true) => (CLOSE_RED.gamma_multiply(0.9), Color32::WHITE),
                ("close", true, false) => (CLOSE_RED, Color32::WHITE),
                (_, true, true) => (pal.caption_pressed, glyph_col),
                (_, true, false) => (pal.caption_hover, glyph_col),
                _ => (Color32::TRANSPARENT, glyph_col),
            };
            painter.rect_filled(r, CornerRadius::ZERO, fill);

            let c = r.center();
            if has_icons {
                let glyph = match kind {
                    "min" => "\u{E921}",
                    "max" if maximized => "\u{E923}",
                    "max" => "\u{E922}",
                    _ => "\u{E8BB}",
                };
                painter.text(c, Align2::CENTER_CENTER, glyph, icon_font(10.0), fg);
            } else {
                let s = Stroke::new(1.0, fg);
                match kind {
                    "min" => {
                        painter.line_segment([c + vec2(-5.0, 0.0), c + vec2(5.0, 0.0)], s);
                    }
                    "max" => {
                        painter.rect_stroke(
                            Rect::from_center_size(c, vec2(10.0, 10.0)),
                            CornerRadius::same(2),
                            s,
                            StrokeKind::Inside,
                        );
                    }
                    _ => {
                        painter.line_segment([c + vec2(-5.0, -5.0), c + vec2(5.0, 5.0)], s);
                        painter.line_segment([c + vec2(5.0, -5.0), c + vec2(-5.0, 5.0)], s);
                    }
                }
            }

            if clicked {
                match kind {
                    "min" => {
                        if self.minimize_to_tray && crate::tray::is_available() {
                            crate::tray::hide_window();
                        } else {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
                        }
                    }
                    "max" => ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized)),
                    "close" => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                    _ => {}
                }
            }
        }
    }

    fn draw_nav_rail(&mut self, ui: &mut Ui, compact: bool) {
        let pal = p();
        let full = ui.max_rect();
        let pad = if compact { 10.0 } else { 14.0 };
        let inner = Rect::from_min_max(
            pos2(full.left() + pad, full.top() + 12.0),
            pos2(full.right() - pad, full.bottom() - 14.0),
        );

        let ready_slots = self.ready_slot_count();
        let active_dl = self.active_download_count();
        let mut y = inner.top();

        let section = |ui: &mut Ui, y: &mut f32, label: &str| {
            if compact {
                *y += 8.0;
            } else {
                ui.painter().text(
                    pos2(inner.left() + 10.0, *y + 8.0),
                    Align2::LEFT_CENTER,
                    label,
                    regular_font(type_scale::LABEL),
                    pal.text_3,
                );
                *y += 24.0;
            }
        };

        section(ui, &mut y, "Hosting");
        let items: [(NavTab, IconKind, &str, Pill); 8] = [
            (
                NavTab::Server,
                IconKind::Server,
                "Local Server",
                (ready_slots > 0).then(|| (ready_slots.to_string(), pal.green)),
            ),
            (
                NavTab::Models,
                IconKind::Models,
                "Models",
                if active_dl > 0 {
                    Some((format!("{active_dl}"), pal.accent))
                } else {
                    (!self.local_models.is_empty())
                        .then(|| (self.local_models.len().to_string(), pal.text_3))
                },
            ),
            (
                NavTab::Presets,
                IconKind::Sliders,
                "Presets",
                (!self.config.model_presets.is_empty())
                    .then(|| (self.config.model_presets.len().to_string(), pal.text_3)),
            ),
            (
                NavTab::Hardware,
                IconKind::Hardware,
                "Hardware & Runtime",
                self.runtime_binary
                    .is_none()
                    .then(|| ("!".to_string(), pal.amber)),
            ),
            (NavTab::Statistics, IconKind::Activity, "Statistics", None),
            (NavTab::Routing, IconKind::Send, "Routing", None),
            (NavTab::Providers, IconKind::Key, "Providers", None),
            (NavTab::Cluster, IconKind::Refresh, "Cluster", None),
        ];
        for (tab, icon, label, pill) in items {
            if nav_item(
                ui,
                &mut y,
                inner,
                compact,
                icon,
                label,
                pill,
                self.nav == tab,
            ) {
                self.nav = tab;
            }
        }

        y += 14.0;
        ui.painter().line_segment(
            [pos2(inner.left() + 6.0, y), pos2(inner.right() - 6.0, y)],
            Stroke::new(1.0, pal.line_soft),
        );
        y += 12.0;
        section(ui, &mut y, "Utility");
        if nav_item(
            ui,
            &mut y,
            inner,
            compact,
            IconKind::Playground,
            "Playground",
            None,
            self.nav == NavTab::Playground,
        ) {
            self.nav = NavTab::Playground;
        }

        // Footer: runtime + primary accelerator.
        let backend = self
            .runtime_binary
            .as_ref()
            .map(|b| b.backend)
            .unwrap_or_else(|| {
                self.hardware
                    .resolve_backend(self.config.backend_preference)
            });
        let ready = self.runtime_binary.is_some();
        let dot_col = if ready { pal.green } else { pal.amber };
        let gpu_name = self
            .hardware
            .primary_gpu()
            .map(|g| g.name.clone())
            .unwrap_or_else(|| "CPU only".into());
        let version = self
            .runtime_binary
            .as_ref()
            .and_then(|b| b.version.clone())
            .unwrap_or_default();
        let painter = ui.painter();
        if compact {
            let c = pos2(full.center().x, inner.bottom() - 10.0);
            status_dot(painter, c, dot_col, None);
            ui.interact(
                Rect::from_center_size(c, vec2(28.0, 28.0)),
                Id::unique("enif_rail_footer"),
                Sense::hover(),
            )
            .on_hover_text(format!(
                "{} runtime · {}",
                backend.short_name().to_uppercase(),
                if ready { "ready" } else { "not installed" }
            ));
        } else {
            let top = inner.bottom() - 80.0;
            painter.line_segment(
                [
                    pos2(inner.left() + 6.0, top),
                    pos2(inner.right() - 6.0, top),
                ],
                Stroke::new(1.0, pal.line_soft),
            );
            painter.text(
                pos2(inner.left() + 10.0, top + 16.0),
                Align2::LEFT_CENTER,
                "Runtime",
                semibold_font(type_scale::OVERLINE),
                pal.text_3,
            );
            let status = if ready {
                if version.is_empty() {
                    format!("{} · ready", backend.short_name().to_uppercase())
                } else {
                    format!("{} · {version}", backend.short_name().to_uppercase())
                }
            } else {
                format!("{} · not installed", backend.short_name().to_uppercase())
            };
            status_dot(
                painter,
                pos2(inner.right() - 14.0, top + 16.0),
                dot_col,
                None,
            );
            paint_text_fit(
                painter,
                pos2(inner.left() + 10.0, top + 34.0),
                Align2::LEFT_CENTER,
                &status,
                semibold_font(type_scale::LABEL),
                if ready { pal.text } else { pal.amber },
                inner.width() - 20.0,
            );
            paint_text_fit(
                painter,
                pos2(inner.left() + 10.0, top + 50.0),
                Align2::LEFT_CENTER,
                &gpu_name,
                regular_font(type_scale::CAPTION),
                pal.text_3,
                inner.width() - 20.0,
            );

            // Version + clickable "Check updates" micro-action
            let ver_y = top + 70.0;
            painter.text(
                pos2(inner.left() + 10.0, ver_y),
                Align2::LEFT_CENTER,
                concat!("v", env!("CARGO_PKG_VERSION")),
                mono_font(type_scale::CAPTION - 1.0),
                pal.text_3,
            );
            let check_rect = Rect::from_min_max(
                pos2(inner.right() - 82.0, ver_y - 9.0),
                pos2(inner.right() - 6.0, ver_y + 9.0),
            );
            let check_resp =
                ui.interact(check_rect, Id::unique("enif_check_updates"), Sense::click());
            let check_label = if self.update_checking {
                "Checking…"
            } else {
                "Check updates"
            };
            let check_col = if check_resp.hovered() {
                pal.accent
            } else {
                pal.text_2
            };
            ui.painter().text(
                pos2(check_rect.right(), ver_y),
                Align2::RIGHT_CENTER,
                check_label,
                regular_font(type_scale::CAPTION - 0.5),
                check_col,
            );
            if check_resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if check_resp.clicked() && !self.update_checking {
                self.update_checking = true;
                self.send(BackendCommand::CheckAppUpdate { force: true });
            }
        }
    }

    fn draw_toast(&mut self, ctx: &egui::Context) {
        let Some(toast) = self.toast.clone() else {
            return;
        };
        let pal = p();
        let mut dismiss = false;
        egui::Area::new(Id::unique("enif_toast"))
            .order(Order::Foreground)
            .anchor(Align2::RIGHT_BOTTOM, vec2(-20.0, -20.0))
            .interactable(true)
            .show(ctx, |ui| {
                Frame::NONE
                    .fill(pal.raised)
                    .stroke(Stroke::new(1.0, pal.line))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin {
                        left: 14,
                        right: 8,
                        top: 10,
                        bottom: 10,
                    })
                    .shadow(egui::epaint::Shadow {
                        offset: [0, 10],
                        blur: 30,
                        spread: 0,
                        color: pal.shadow,
                    })
                    .show(ui, |ui| {
                        ui.set_max_width(TOAST_MAX_W);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 10.0;
                            let (col, ic) = if toast.is_error {
                                (pal.red, IconKind::Warning)
                            } else {
                                (pal.green, IconKind::Check)
                            };
                            let (r, _) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::hover());
                            ui.painter()
                                .circle_filled(r.center(), 11.0, alpha(col, 0.16));
                            draw_icon(ui.painter(), r.center(), 12.0, ic, col);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&toast.message)
                                        .font(regular_font(type_scale::BODY))
                                        .color(pal.text),
                                )
                                .wrap(),
                            );
                            if icon_button(ui, IconKind::Close, "", 24.0).clicked() {
                                dismiss = true;
                            }
                        });
                    });
            });
        if dismiss {
            self.toast = None;
        }
    }
}

/// Height of the first-run runtime banner.
pub const BANNER_H: f32 = 76.0;

fn gib(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    format!("{:.1}", bytes as f64 / GIB)
}

fn titlebar_meter(ui: &mut Ui, label: &str, value: &str, ratio: f32, width: f32) {
    let pal = p();
    let (rect, _) = ui.allocate_exact_size(vec2(width, 26.0), Sense::hover());
    let painter = ui.painter();
    painter.text(
        pos2(rect.left(), rect.top() + 7.0),
        Align2::LEFT_CENTER,
        label,
        semibold_font(type_scale::OVERLINE),
        pal.text_3,
    );
    painter.text(
        pos2(rect.right(), rect.top() + 7.0),
        Align2::RIGHT_CENTER,
        format!("{value} GiB"),
        mono_font(type_scale::CAPTION - 0.5),
        pal.text_2,
    );
    let bar = Rect::from_min_size(pos2(rect.left(), rect.bottom() - 6.0), vec2(width, 3.0));
    painter.rect_filled(bar, CornerRadius::same(2), pal.line);
    let r = ratio.clamp(0.0, 1.0);
    let col = if r > 0.9 {
        pal.red
    } else if r > 0.8 {
        pal.amber
    } else {
        pal.text_2
    };
    painter.rect_filled(
        Rect::from_min_size(bar.min, vec2((width * r).max(2.0), 3.0)),
        CornerRadius::same(2),
        col,
    );
}

#[allow(clippy::too_many_arguments)]
fn nav_item(
    ui: &mut Ui,
    y: &mut f32,
    inner: Rect,
    compact: bool,
    icon: IconKind,
    label: &str,
    pill: Pill,
    active: bool,
) -> bool {
    let pal = p();
    let h = 36.0;
    let rect = Rect::from_min_size(pos2(inner.left(), *y), vec2(inner.width(), h));
    *y += h + 2.0;
    let resp = ui
        .interact(rect, Id::unique(("enif_nav", label)), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let resp = if compact {
        resp.on_hover_text(label)
    } else {
        resp
    };
    let painter = ui.painter();
    let fill = if active {
        if pal.dark { pal.raised } else { pal.surface }
    } else if resp.hovered() {
        alpha(pal.hover, 0.7)
    } else {
        Color32::TRANSPARENT
    };
    painter.rect_filled(rect, CornerRadius::same(7), fill);
    if active {
        if !pal.dark {
            painter.rect_stroke(
                rect,
                CornerRadius::same(7),
                Stroke::new(1.0, pal.line),
                StrokeKind::Inside,
            );
        }
        painter.rect_filled(
            Rect::from_min_size(pos2(rect.left(), rect.center().y - 8.0), vec2(3.0, 16.0)),
            CornerRadius::same(2),
            pal.accent,
        );
    }
    let icon_col = if active {
        pal.accent
    } else if resp.hovered() {
        pal.text
    } else {
        pal.text_2
    };
    if compact {
        draw_icon(painter, rect.center(), 16.0, icon, icon_col);
        if let Some((_, col)) = pill {
            painter.circle_filled(rect.right_top() + vec2(-10.0, 9.0), 3.5, col);
        }
    } else {
        draw_icon(
            painter,
            pos2(rect.left() + 20.0, rect.center().y),
            15.0,
            icon,
            icon_col,
        );
        // Trailing indicator: count pill, or a plain attention dot for warnings ("!").
        let mut trailing_w = 0.0;
        if let Some((text, col)) = pill {
            if text == "!" {
                status_dot(
                    painter,
                    pos2(rect.right() - 10.0, rect.center().y),
                    col,
                    None,
                );
                trailing_w = 14.0;
            } else {
                let g = painter.layout_no_wrap(text, semibold_font(type_scale::CAPTION - 0.5), col);
                let pw = (g.size().x + 12.0).max(20.0);
                let pr = Rect::from_center_size(
                    pos2(rect.right() - 10.0 - pw / 2.0, rect.center().y),
                    vec2(pw, 18.0),
                );
                painter.rect_filled(pr, CornerRadius::same(9), alpha(col, 0.16));
                painter.galley(pr.center() - g.size() / 2.0, g, col);
                trailing_w = pw + 14.0;
            }
        }
        paint_text_fit(
            painter,
            pos2(rect.left() + 38.0, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            if active {
                semibold_font(type_scale::BODY)
            } else {
                regular_font(type_scale::BODY)
            },
            if active || resp.hovered() {
                pal.text
            } else {
                pal.text_2
            },
            rect.width() - 38.0 - trailing_w - 4.0,
        );
    }
    resp.clicked()
}

impl eframe::App for EnifApp {
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        crate::clipboard::on_raw_input(raw_input);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_backend();
        if crate::tray::take_quit_requested() {
            self.tray_quitting = true;
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if self.update_ready_to_close {
            self.update_ready_to_close = false;
            self.tray_quitting = true;
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if self.minimize_to_tray
            && !self.tray_quitting
            && crate::tray::is_available()
            && ui.ctx().input(|i| i.viewport().close_requested())
        {
            ui.ctx()
                .send_viewport_cmd(egui::ViewportCommand::CancelClose);
            crate::tray::hide_window();
        }
        self.draw_ui(ui);
        crate::clipboard::forward_copies(ui.ctx(), &mut self.clipboard_primed);
        ui.ctx()
            .request_repaint_after(Duration::from_millis(if self.playground_streaming {
                REPAINT_STREAM_MS
            } else {
                REPAINT_IDLE_MS
            }));
    }
}
