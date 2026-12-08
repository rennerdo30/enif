use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Button, Color32, CornerRadius, Layout, Margin, RichText, Stroke, Ui, vec2,
};
use enif_core::{AppConfig, LocalModel, format_bytes};
use enif_hf::{DownloadStatus, DownloadTaskInfo, HfGgufOption, HfRepoSummary};
use enif_hw::HardwareSnapshot;
use enif_runtime::{LoadedSlotInfo, RuntimeBinary, SlotStatus};
use enif_server::RequestLogEntry;

use crate::backend::{BackendBridge, BackendCommand, BackendEvent};
use crate::theme::{Palette, install_theme, mini_gauge, mono, semibold};
use crate::views;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavTab {
    Server,
    Models,
    Hardware,
    Playground,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelsSubTab {
    Local,
    Discover,
    Downloads,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnippetLang {
    Curl,
    Python,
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
    pub config: AppConfig,
    pub nav: NavTab,
    pub models_subtab: ModelsSubTab,

    // Server & runtime live state
    pub server_running: bool,
    pub server_endpoint: String,
    pub server_error: Option<String>,
    pub hardware: HardwareSnapshot,
    pub runtime_binary: Option<RuntimeBinary>,
    pub runtime_install_progress: Option<(u64, u64, String)>,
    pub local_models: Vec<LocalModel>,
    pub slots: Vec<LoadedSlotInfo>,
    pub request_logs: Vec<RequestLogEntry>,

    // UI selection & input state
    pub quick_load_model_id: Option<String>,
    pub show_api_key: bool,
    pub snippet_lang: SnippetLang,
    pub log_filter: String,
    pub selected_log_id: Option<uuid::Uuid>,
    pub local_model_filter: String,
    pub selected_preset_target: Option<String>,

    // Hugging Face Discover state
    pub hf_query: String,
    pub hf_searching: bool,
    pub hf_error: Option<String>,
    pub hf_results: Vec<HfRepoSummary>,
    pub hf_selected_repo: Option<String>,
    pub hf_loading_files: bool,
    pub hf_selected_files: Vec<HfGgufOption>,
    pub downloads: Vec<DownloadTaskInfo>,

    // Secondary Playground state
    pub playground_model: Option<String>,
    pub playground_system_prompt: String,
    pub playground_temperature: f32,
    pub playground_max_tokens: u32,
    pub playground_input: String,
    pub playground_messages: Vec<PlaygroundMessage>,
    pub playground_streaming: bool,
    pub playground_last_metrics: Option<(Option<u64>, Option<f64>)>,

    // Toast notification
    pub toast: Option<Toast>,
}

impl EnifApp {
    pub fn new_live(cc: &eframe::CreationContext<'_>) -> Self {
        install_theme(&cc.egui_ctx);
        let config = AppConfig::load_or_default();
        let hardware = enif_hw::detect_hardware();
        let endpoint = config.server.api_v1_url();
        let bridge = BackendBridge::spawn(config.clone());

        Self {
            bridge: Some(bridge),
            config,
            nav: NavTab::Server,
            models_subtab: ModelsSubTab::Local,
            server_running: false,
            server_endpoint: endpoint,
            server_error: None,
            hardware,
            runtime_binary: None,
            runtime_install_progress: None,
            local_models: Vec::new(),
            slots: Vec::new(),
            request_logs: Vec::new(),
            quick_load_model_id: None,
            show_api_key: false,
            snippet_lang: SnippetLang::Curl,
            log_filter: String::new(),
            selected_log_id: None,
            local_model_filter: String::new(),
            selected_preset_target: None,
            hf_query: String::new(),
            hf_searching: false,
            hf_error: None,
            hf_results: Vec::new(),
            hf_selected_repo: None,
            hf_loading_files: false,
            hf_selected_files: Vec::new(),
            downloads: Vec::new(),
            playground_model: None,
            playground_system_prompt: "You are a concise, helpful assistant.".into(),
            playground_temperature: 0.7,
            playground_max_tokens: 512,
            playground_input: String::new(),
            playground_messages: Vec::new(),
            playground_streaming: false,
            playground_last_metrics: None,
            toast: None,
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

    pub fn load_model_by_id(&mut self, model_id: &str) {
        let Some(model) = self.local_models.iter().find(|m| m.id == model_id).cloned() else {
            self.push_toast(format!("Model '{model_id}' not found"), true);
            return;
        };
        let preset = self.config.preset_for(&model.id);
        self.push_toast(format!("Loading {}…", model.display_name), false);
        self.send(BackendCommand::LoadModel {
            model: Box::new(model),
            preset: Box::new(preset),
            config: Box::new(self.config.clone()),
        });
    }

    pub fn trigger_hf_search(&mut self) {
        self.hf_searching = true;
        self.hf_error = None;
        self.send(BackendCommand::SearchHf {
            query: self.hf_query.clone(),
            token: self.config.hf_token.clone(),
        });
    }

    pub fn select_hf_repo(&mut self, repo_id: String) {
        self.hf_selected_repo = Some(repo_id.clone());
        self.hf_loading_files = true;
        self.hf_selected_files.clear();
        self.send(BackendCommand::FetchHfFiles {
            repo_id,
            token: self.config.hf_token.clone(),
        });
    }

    pub fn push_toast(&mut self, message: impl Into<String>, is_error: bool) {
        self.toast = Some(Toast {
            message: message.into(),
            is_error,
            created_at: Instant::now(),
        });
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
                    self.hardware = hw;
                }
                BackendEvent::RuntimeDiscovered(bin) => {
                    self.runtime_binary = bin;
                }
                BackendEvent::RuntimeInstallProgress {
                    downloaded,
                    total,
                    message,
                } => {
                    self.runtime_install_progress = Some((downloaded, total, message));
                }
                BackendEvent::RuntimeInstalled(res) => {
                    self.runtime_install_progress = None;
                    match res {
                        Ok(bin) => {
                            self.push_toast(
                                format!(
                                    "Installed llama.cpp {} ({})",
                                    bin.version.as_deref().unwrap_or("latest"),
                                    bin.backend.short_name()
                                ),
                                false,
                            );
                            self.runtime_binary = Some(bin);
                        }
                        Err(err) => {
                            self.push_toast(format!("Runtime install failed: {err}"), true);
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
                    Ok(()) => self.push_toast(format!("Loaded '{model_id}'"), false),
                    Err(err) => self.push_toast(format!("Load '{model_id}' failed: {err}"), true),
                },
                BackendEvent::RequestLogsUpdated(logs) => {
                    self.request_logs = logs;
                }
                BackendEvent::HfSearchResults(res) => {
                    self.hf_searching = false;
                    match res {
                        Ok(list) => {
                            self.hf_results = list;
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
            }
        }

        if let Some(toast) = &self.toast
            && toast.created_at.elapsed() > Duration::from_secs(5)
        {
            self.toast = None;
        }
    }

    pub fn draw_ui(&mut self, ui: &mut egui::Ui) {
        // Persistent top control bar (1-second glance: server toggle, endpoint, VRAM/RAM)
        egui::Panel::top("enif_top_bar")
            .exact_size(54.0)
            .frame(
                egui::Frame::NONE
                    .fill(Palette::BG_SIDEBAR)
                    .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(14, 8)),
            )
            .show(ui, |ui| {
                self.draw_top_bar(ui);
            });

        // Clean left navigation rail
        egui::Panel::left("enif_nav_rail")
            .exact_size(166.0)
            .resizable(false)
            .frame(
                egui::Frame::NONE
                    .fill(Palette::BG_SIDEBAR)
                    .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(10, 12)),
            )
            .show(ui, |ui| {
                self.draw_nav_rail(ui);
            });

        // Main workspace canvas
        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(Palette::BG_CANVAS)
                    .inner_margin(Margin::same(12)),
            )
            .show(ui, |ui| {
                if let Some(toast) = self.toast.clone() {
                    let (fg, bg) = if toast.is_error {
                        (Palette::RED, Palette::RED_BG)
                    } else {
                        (Palette::GREEN, Palette::GREEN_BG)
                    };
                    egui::Frame::NONE
                        .fill(bg)
                        .stroke(Stroke::new(1.0, fg.linear_multiply(0.5)))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(semibold(&toast.message, 12.0, fg));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui.small_button("Dismiss").clicked() {
                                        self.toast = None;
                                    }
                                });
                            });
                        });
                    ui.add_space(8.0);
                }

                match self.nav {
                    NavTab::Server => views::server::draw(self, ui),
                    NavTab::Models => views::models::draw(self, ui),
                    NavTab::Hardware => views::hardware::draw(self, ui),
                    NavTab::Playground => views::playground::draw(self, ui),
                }
            });
    }

    fn draw_top_bar(&mut self, ui: &mut Ui) {
        let full_w = ui.available_width();
        ui.allocate_ui_with_layout(
            vec2(full_w, 38.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                // Brand + status dot
                let dot_color = if self.server_running {
                    Palette::GREEN
                } else {
                    Palette::TEXT_MUTED
                };
                let (dot_rect, _) = ui.allocate_exact_size(vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 4.5, dot_color);

                ui.label(semibold("ENIF", 16.0, Palette::TEXT_PRIMARY));
                ui.add_space(6.0);

                // One-click Start / Stop Server button
                if self.server_running {
                    if ui
                        .add(
                            Button::new(semibold("Stop Server", 12.5, Palette::RED))
                                .fill(Palette::RED_BG)
                                .stroke(Stroke::new(1.0, Palette::RED.linear_multiply(0.5)))
                                .min_size(vec2(96.0, 30.0)),
                        )
                        .clicked()
                    {
                        self.send(BackendCommand::StopServer);
                    }
                } else if ui
                    .add(
                        Button::new(semibold("Start Server", 12.5, Color32::WHITE))
                            .fill(Color32::from_rgb(22, 163, 74))
                            .min_size(vec2(98.0, 30.0)),
                    )
                    .clicked()
                {
                    self.server_error = None;
                    self.send(BackendCommand::StartServer(self.config.clone()));
                }

                ui.add_space(6.0);

                // Active Endpoint pill + Copy button
                let endpoint = self.active_endpoint_v1();
                egui::Frame::NONE
                    .fill(Palette::BG_INPUT)
                    .stroke(Stroke::new(
                        1.0,
                        if self.server_running {
                            Palette::GREEN.linear_multiply(0.4)
                        } else {
                            Palette::BORDER
                        },
                    ))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(9, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(mono(
                                &endpoint,
                                12.0,
                                if self.server_running {
                                    Palette::TEXT_PRIMARY
                                } else {
                                    Palette::TEXT_MUTED
                                },
                            ));
                            if ui.small_button("Copy").clicked() {
                                ui.ctx().copy_text(endpoint.clone());
                                self.push_toast("Copied API endpoint URL", false);
                            }
                        });
                    });

                // Right side: Live VRAM & System RAM telemetry gauges
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let ram_total = self.hardware.ram_total_bytes.max(1);
                    let ram_used = self.hardware.ram_used_bytes;
                    let ram_ratio = (ram_used as f32 / ram_total as f32).clamp(0.0, 1.0);
                    mini_gauge(
                        ui,
                        "RAM",
                        &format!(
                            "{} / {}",
                            format_bytes(ram_used),
                            format_bytes(ram_total)
                        ),
                        ram_ratio,
                        Palette::ACCENT,
                        178.0,
                    );

                    ui.add_space(16.0);

                    let vram_total = self.hardware.total_vram_bytes();
                    let vram_used = self.hardware.used_vram_bytes();
                    if vram_total > 0 {
                        let vram_ratio = (vram_used as f32 / vram_total as f32).clamp(0.0, 1.0);
                        mini_gauge(
                            ui,
                            "VRAM",
                            &format!(
                                "{} / {}",
                                format_bytes(vram_used),
                                format_bytes(vram_total)
                            ),
                            vram_ratio,
                            if vram_ratio > 0.85 {
                                Palette::AMBER
                            } else {
                                Palette::GREEN
                            },
                            178.0,
                        );
                    } else {
                        mini_gauge(ui, "GPU", "CPU Fallback", 0.0, Palette::TEXT_MUTED, 140.0);
                    }
                });
            },
        );
    }

    fn draw_nav_rail(&mut self, ui: &mut Ui) {
        ui.set_width(ui.available_width());

        let ready_slots = self
            .slots
            .iter()
            .filter(|s| s.status == SlotStatus::Ready)
            .count();
        let active_dl = self
            .downloads
            .iter()
            .filter(|d| {
                matches!(
                    d.status,
                    DownloadStatus::Queued
                        | DownloadStatus::Downloading
                        | DownloadStatus::Verifying
                )
            })
            .count();

        ui.label(semibold("HOSTING", 10.5, Palette::TEXT_MUTED));
        ui.add_space(4.0);

        nav_item(
            ui,
            "Local Server",
            (ready_slots > 0).then(|| ready_slots.to_string()),
            self.nav == NavTab::Server,
            || self.nav = NavTab::Server,
        );
        nav_item(
            ui,
            "Models & Hub",
            if active_dl > 0 {
                Some(format!("{active_dl}↓"))
            } else if !self.local_models.is_empty() {
                Some(self.local_models.len().to_string())
            } else {
                None
            },
            self.nav == NavTab::Models,
            || self.nav = NavTab::Models,
        );
        nav_item(
            ui,
            "Hardware & Runtime",
            None,
            self.nav == NavTab::Hardware,
            || self.nav = NavTab::Hardware,
        );

        ui.add_space(12.0);
        ui.separator();
        ui.add_space(8.0);
        ui.label(semibold("UTILITY", 10.5, Palette::TEXT_MUTED));
        ui.add_space(4.0);

        nav_item(
            ui,
            "Quick Playground",
            None,
            self.nav == NavTab::Playground,
            || self.nav = NavTab::Playground,
        );

        // Bottom hardware summary footer in sidebar
        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            egui::Frame::NONE
                .fill(Palette::BG_INPUT)
                .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(8, 7))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let backend = self
                        .runtime_binary
                        .as_ref()
                        .map(|b| b.backend)
                        .unwrap_or_else(|| {
                            self.hardware.resolve_backend(self.config.backend_preference)
                        });
                    ui.label(semibold(
                        format!("Backend: {}", backend.short_name().to_uppercase()),
                        11.5,
                        Palette::ACCENT,
                    ));
                    let gpu_name = self
                        .hardware
                        .primary_gpu()
                        .map(|g| g.name.as_str())
                        .unwrap_or("CPU Only");
                    ui.label(
                        RichText::new(gpu_name)
                            .color(Palette::TEXT_SECONDARY)
                            .size(11.0),
                    );
                });
        });
    }
}

fn nav_item(
    ui: &mut Ui,
    label: &str,
    pill: Option<String>,
    active: bool,
    mut on_click: impl FnMut(),
) {
    let fill = if active {
        Palette::ACCENT_DIM.linear_multiply(0.75)
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if active {
        Stroke::new(1.0, Palette::ACCENT.linear_multiply(0.6))
    } else {
        Stroke::NONE
    };

    let resp = egui::Frame::NONE
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(9, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(semibold(
                    label,
                    12.5,
                    if active {
                        Palette::TEXT_PRIMARY
                    } else {
                        Palette::TEXT_SECONDARY
                    },
                ));
                if let Some(text) = pill {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        egui::Frame::NONE
                            .fill(if active {
                                Palette::ACCENT
                            } else {
                                Palette::BG_ELEVATED
                            })
                            .corner_radius(CornerRadius::same(9))
                            .inner_margin(Margin::symmetric(6, 1))
                            .show(ui, |ui| {
                                ui.label(semibold(
                                    text,
                                    10.5,
                                    if active {
                                        Palette::BG_CANVAS
                                    } else {
                                        Palette::TEXT_SECONDARY
                                    },
                                ));
                            });
                    });
                }
            });
        })
        .response
        .interact(egui::Sense::click());

    if resp.clicked() {
        on_click();
    }
    ui.add_space(3.0);
}

impl eframe::App for EnifApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_backend();
        self.draw_ui(ui);
        // Refresh periodically for live VRAM/RAM gauges, download speeds, and incoming requests.
        ui.ctx()
            .request_repaint_after(Duration::from_millis(if self.playground_streaming {
                33
            } else {
                400
            }));
    }
}
