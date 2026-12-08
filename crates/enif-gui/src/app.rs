use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Align2, Button, Color32, CornerRadius, FontFamily, FontId, Layout, Margin,
    ProgressBar, Rect, RichText, Sense, Stroke, StrokeKind, Ui, pos2, vec2,
};
use enif_core::{AppConfig, LocalModel, format_bytes};
use enif_hf::{DownloadStatus, DownloadTaskInfo, HfGgufOption, HfRepoSummary};
use enif_hw::HardwareSnapshot;
use enif_runtime::{LoadedSlotInfo, RuntimeBinary, SlotStatus};
use enif_server::RequestLogEntry;

use crate::backend::{BackendBridge, BackendCommand, BackendEvent};
use crate::frame;
use crate::theme::{self, Palette, install_theme, mini_gauge, mono, semibold};
use crate::views;
use crate::widgets::{IconKind, draw_enif_emblem, draw_icon, primary_button};

const TITLEBAR_HEIGHT: f32 = 46.0;
const CAPTION_BTN_WIDTH: f32 = 46.0;
const CAPTION_BTNS_TOTAL: f32 = CAPTION_BTN_WIDTH * 3.0;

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
    pub pending_load_after_install: Option<String>,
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

        let ctx_for_repaint = cc.egui_ctx.clone();
        let custom_chrome = frame::install(cc, move || {
            ctx_for_repaint.request_repaint();
        });

        let config = AppConfig::load_or_default();
        let hardware = enif_hw::detect_hardware();
        let endpoint = config.server.api_v1_url();
        let bridge = BackendBridge::spawn(config.clone());

        Self {
            bridge: Some(bridge),
            custom_chrome,
            config,
            nav: NavTab::Server,
            models_subtab: ModelsSubTab::Local,
            server_running: false,
            server_endpoint: endpoint,
            server_error: None,
            hardware,
            runtime_binary: None,
            runtime_install_progress: None,
            pending_load_after_install: None,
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

    /// Triggers one-click installation of the recommended `llama.cpp` runtime binary.
    pub fn start_auto_install_runtime(&mut self) {
        if self.runtime_install_progress.is_some() {
            return;
        }
        let backend = self.hardware.resolve_backend(self.config.backend_preference);
        self.runtime_install_progress = Some((
            0,
            0,
            format!(
                "Downloading official llama.cpp ({}) runtime…",
                backend.short_name().to_uppercase()
            ),
        ));
        self.send(BackendCommand::InstallRuntime {
            backend,
            runtime_dir: self.config.runtime_dir.clone(),
        });
    }

    /// Loads a model, or seamlessly auto-installs the recommended runtime first and loads it
    /// immediately upon completion if `llama-server` isn't installed yet.
    pub fn load_model_by_id(&mut self, model_id: &str) {
        let Some(model) = self.local_models.iter().find(|m| m.id == model_id).cloned() else {
            self.push_toast(format!("Model '{model_id}' not found"), true);
            return;
        };

        if self.runtime_binary.is_none() {
            let backend = self.hardware.resolve_backend(self.config.backend_preference);
            self.pending_load_after_install = Some(model.id.clone());
            self.start_auto_install_runtime();
            self.push_toast(
                format!(
                    "Auto-installing {} runtime — will load {} automatically once ready",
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
                            let ver = bin.version.as_deref().unwrap_or("latest").to_string();
                            let backend_name = bin.backend.short_name().to_uppercase();
                            self.runtime_binary = Some(bin);
                            if let Some(pending_id) = self.pending_load_after_install.take() {
                                self.push_toast(
                                    format!(
                                        "Installed llama.cpp {ver} ({backend_name}) — loading model…"
                                    ),
                                    false,
                                );
                                self.load_model_by_id(&pending_id);
                            } else {
                                self.push_toast(
                                    format!("Installed llama.cpp {ver} ({backend_name})"),
                                    false,
                                );
                            }
                        }
                        Err(err) => {
                            self.pending_load_after_install = None;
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
                    Ok(()) => self.push_toast(format!("Loaded '{model_id}' into VRAM"), false),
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
            && toast.created_at.elapsed() > Duration::from_secs(6)
        {
            self.toast = None;
        }
    }

    pub fn draw_ui(&mut self, ui: &mut egui::Ui) {
        // Unified modern top title bar + server status + live gauges + native Windows 11 caption controls
        egui::Panel::top("enif_titlebar")
            .exact_size(TITLEBAR_HEIGHT)
            .frame(
                egui::Frame::NONE
                    .fill(Palette::BG_CHROME)
                    .stroke(Stroke::NONE)
                    .inner_margin(Margin::ZERO),
            )
            .show(ui, |ui| {
                self.draw_titlebar(ui);
            });

        // Refined left navigation rail
        egui::Panel::left("enif_nav_rail")
            .exact_size(196.0)
            .resizable(false)
            .frame(
                egui::Frame::NONE
                    .fill(Palette::BG_CHROME)
                    .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(12, 14)),
            )
            .show(ui, |ui| {
                self.draw_nav_rail(ui);
            });

        // Main workspace canvas
        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(Palette::BG_CANVAS)
                    .inner_margin(Margin::same(14)),
            )
            .show(ui, |ui| {
                // Proactive 1-click Runtime Onboarding Banner whenever llama-server is missing!
                if self.runtime_binary.is_none() {
                    self.draw_runtime_onboarding_banner(ui);
                    ui.add_space(10.0);
                }

                // Dismissible toast notification
                if let Some(toast) = self.toast.clone() {
                    let (fg, bg) = if toast.is_error {
                        (Palette::RED, Palette::RED_BG)
                    } else {
                        (Palette::GREEN_BRIGHT, Palette::GREEN_BG)
                    };
                    egui::Frame::NONE
                        .fill(bg)
                        .stroke(Stroke::new(1.0, fg.linear_multiply(0.45)))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(12, 8))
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
                    ui.add_space(10.0);
                }

                match self.nav {
                    NavTab::Server => views::server::draw(self, ui),
                    NavTab::Models => views::models::draw(self, ui),
                    NavTab::Hardware => views::hardware::draw(self, ui),
                    NavTab::Playground => views::playground::draw(self, ui),
                }
            });
    }

    fn draw_runtime_onboarding_banner(&mut self, ui: &mut Ui) {
        let resolved = self.hardware.resolve_backend(self.config.backend_preference);
        let gpu_label = self
            .hardware
            .primary_gpu()
            .map(|g| g.name.clone())
            .unwrap_or_else(|| "CPU".to_string());

        let border_col = if self.runtime_install_progress.is_some() {
            Palette::ACCENT
        } else {
            Palette::AMBER
        };
        let bg_col = if self.runtime_install_progress.is_some() {
            Color32::from_rgb(13, 29, 44)
        } else {
            Color32::from_rgb(33, 25, 13)
        };

        egui::Frame::NONE
            .fill(bg_col)
            .stroke(Stroke::new(1.0, border_col.linear_multiply(0.55)))
            .corner_radius(CornerRadius::same(9))
            .inner_margin(Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                if let Some((done, total, msg)) = self.runtime_install_progress.clone() {
                    ui.horizontal(|ui| {
                        let (ir, _) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::hover());
                        draw_icon(ui.painter(), ir.center(), 14.0, IconKind::Download, Palette::ACCENT);
                        ui.label(semibold(&msg, 12.5, Palette::TEXT_PRIMARY));
                        if total > 0 {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let pct = (done as f64 / total as f64) * 100.0;
                                ui.label(mono(
                                    format!(
                                        "{:.0}% · {} / {}",
                                        pct,
                                        format_bytes(done),
                                        format_bytes(total)
                                    ),
                                    11.5,
                                    Palette::ACCENT,
                                ));
                            });
                        }
                    });
                    ui.add_space(5.0);
                    let frac = if total > 0 {
                        (done as f32 / total as f32).clamp(0.0, 1.0)
                    } else {
                        0.08
                    };
                    ui.add(ProgressBar::new(frac).desired_height(6.0).fill(Palette::ACCENT));
                } else {
                    ui.horizontal(|ui| {
                        let (ir, _) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::hover());
                        draw_icon(ui.painter(), ir.center(), 15.0, IconKind::Zap, Palette::AMBER);

                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.label(semibold(
                                format!(
                                    "Recommended runtime ready to install: llama.cpp ({})",
                                    resolved.short_name().to_uppercase()
                                ),
                                13.0,
                                Palette::TEXT_PRIMARY,
                            ));
                            ui.label(
                                RichText::new(format!(
                                    "Auto-detected {gpu_label} — install the official prebuilt inference engine in one click so models can load immediately."
                                ))
                                .color(Palette::TEXT_SECONDARY)
                                .size(11.5),
                            );
                        });

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if primary_button(
                                ui,
                                &format!("Auto-Install {}", resolved.short_name().to_uppercase()),
                                vec2(148.0, 28.0),
                            )
                            .clicked()
                            {
                                self.start_auto_install_runtime();
                            }
                            if ui.small_button("Choose Backend…").clicked() {
                                self.nav = NavTab::Hardware;
                            }
                        });
                    });
                }
            });
    }

    fn draw_titlebar(&mut self, ui: &mut Ui) {
        let full = ui.max_rect();
        let ppp = ui.ctx().pixels_per_point();

        // Bottom divider hairline along the titlebar.
        ui.painter().line_segment(
            [pos2(full.left(), full.bottom() - 0.5), pos2(full.right(), full.bottom() - 0.5)],
            Stroke::new(1.0, Palette::BORDER_SUBTLE),
        );

        let show_caption = self.custom_chrome || frame::is_custom_frame_active();
        let buttons_left = if show_caption {
            full.right() - CAPTION_BTNS_TOTAL
        } else {
            full.right()
        };

        let mut interactive_spans: Vec<(f32, f32)> = Vec::new();

        // Left & right titlebar content area (stops cleanly before the Windows 11 caption buttons).
        let content_rect = Rect::from_min_max(
            pos2(full.left() + 14.0, full.top()),
            pos2(buttons_left - 12.0, full.bottom()),
        );

        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(content_rect)
                .layout(Layout::left_to_right(Align::Center)),
        );

        // Brand emblem + wordmark (draggable title region)
        let (logo_rect, _) = child.allocate_exact_size(vec2(22.0, 22.0), Sense::hover());
        draw_enif_emblem(child.painter(), logo_rect.center(), 9.5, self.server_running);
        child.add_space(2.0);
        child.label(semibold("ENIF", 15.0, Palette::TEXT_PRIMARY));
        child.add_space(10.0);

        // Interactive cluster 1: Server Power Toggle Pill
        let btn_resp = if self.server_running {
            child.add(
                Button::new(semibold("● Online · Stop", 11.5, Palette::GREEN_BRIGHT))
                    .fill(Palette::GREEN_BG)
                    .stroke(Stroke::new(1.0, Palette::GREEN.linear_multiply(0.55)))
                    .corner_radius(CornerRadius::same(14))
                    .min_size(vec2(108.0, 26.0)),
            )
        } else {
            child.add(
                Button::new(semibold("▶ Start Server", 11.5, Color32::WHITE))
                    .fill(Palette::GREEN)
                    .stroke(Stroke::new(1.0, Palette::GREEN_BRIGHT))
                    .corner_radius(CornerRadius::same(14))
                    .min_size(vec2(108.0, 26.0)),
            )
        };
        interactive_spans.push((btn_resp.rect.left() * ppp, btn_resp.rect.right() * ppp));
        if btn_resp.clicked() {
            if self.server_running {
                self.send(BackendCommand::StopServer);
            } else {
                self.server_error = None;
                self.send(BackendCommand::StartServer(self.config.clone()));
            }
        }

        child.add_space(8.0);

        // Interactive cluster 2: Active Endpoint Pill + Copy button
        let endpoint = self.active_endpoint_v1();
        let pill_resp = egui::Frame::NONE
            .fill(Palette::BG_INPUT)
            .stroke(Stroke::new(
                1.0,
                if self.server_running {
                    Palette::BORDER_HIGHLIGHT
                } else {
                    Palette::BORDER_SUBTLE
                },
            ))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(10, 3))
            .show(&mut child, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(mono(
                        &endpoint,
                        11.5,
                        if self.server_running {
                            Palette::TEXT_PRIMARY
                        } else {
                            Palette::TEXT_MUTED
                        },
                    ));
                    if ui
                        .add(
                            Button::new(semibold("Copy", 10.5, Palette::ACCENT))
                                .fill(Palette::ACCENT_DIM)
                                .corner_radius(CornerRadius::same(10))
                                .min_size(vec2(38.0, 18.0)),
                        )
                        .clicked()
                    {
                        ui.ctx().copy_text(endpoint.clone());
                        self.push_toast("Copied OpenAI API endpoint URL", false);
                    }
                });
            })
            .response;
        interactive_spans.push((pill_resp.rect.left() * ppp, pill_resp.rect.right() * ppp));

        // Right cluster inside titlebar: live compact VRAM & RAM gauges
        let compact_gauges = content_rect.width() < 920.0;
        let gauge_w = if compact_gauges { 134.0 } else { 174.0 };
        child.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let ram_total = self.hardware.ram_total_bytes.max(1);
            let ram_used = self.hardware.ram_used_bytes;
            let ram_ratio = (ram_used as f32 / ram_total as f32).clamp(0.0, 1.0);
            let ram_text = if compact_gauges {
                format!("{}/{}", format_gib_short(ram_used), format_gib_short(ram_total))
            } else {
                format!("{} / {}", format_bytes(ram_used), format_bytes(ram_total))
            };
            mini_gauge(ui, "RAM", &ram_text, ram_ratio, Palette::ACCENT, gauge_w);

            ui.add_space(12.0);

            let vram_total = self.hardware.total_vram_bytes();
            let vram_used = self.hardware.used_vram_bytes();
            if vram_total > 0 {
                let vram_ratio = (vram_used as f32 / vram_total as f32).clamp(0.0, 1.0);
                let vram_text = if compact_gauges {
                    format!(
                        "{}/{}",
                        format_gib_short(vram_used),
                        format_gib_short(vram_total)
                    )
                } else {
                    format!("{} / {}", format_bytes(vram_used), format_bytes(vram_total))
                };
                mini_gauge(
                    ui,
                    "VRAM",
                    &vram_text,
                    vram_ratio,
                    if vram_ratio > 0.85 {
                        Palette::AMBER
                    } else {
                        Palette::GREEN
                    },
                    gauge_w,
                );
            }
        });

        // Native Windows 11 Minimize / Maximize (Snap Layouts) / Close caption buttons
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
                Rect::from_min_max(
                    pos2(buttons_left, full.top()),
                    pos2(full.right(), full.bottom()),
                ),
            );
        }
    }

    /// Windows 11 caption buttons with authentic Segoe Fluent Icons glyphs, hover washes,
    /// red close highlight, and native `HTMAXBUTTON` Snap Layouts hover state.
    fn draw_caption_buttons(&self, ui: &mut Ui, rect: Rect) {
        let ctx = ui.ctx().clone();
        let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
        let focused = ctx.input(|i| i.viewport().focused.unwrap_or(true));
        let glyph_col = if focused {
            Palette::TEXT_PRIMARY
        } else {
            Palette::TEXT_MUTED
        };
        let icon_font = FontId::new(10.0, FontFamily::Name(theme::ICONS.into()));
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
                let resp =
                    ui.interact(r, egui::Id::unique(("enif_caption", kind)), Sense::click());
                (
                    resp.hovered(),
                    resp.is_pointer_button_down_on(),
                    resp.clicked(),
                )
            };

            let close_red = Color32::from_rgb(0xC4, 0x2B, 0x1C);
            let (fill, fg) = match (kind, hovered, pressed) {
                ("close", true, true) => (Color32::from_rgb(0xA6, 0x24, 0x18), Color32::WHITE),
                ("close", true, false) => (close_red, Color32::WHITE),
                (_, true, true) => (Color32::from_rgba_unmultiplied(255, 255, 255, 24), glyph_col),
                (_, true, false) => (Color32::from_rgba_unmultiplied(255, 255, 255, 16), glyph_col),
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
                painter.text(c, Align2::CENTER_CENTER, glyph, icon_font.clone(), fg);
            } else {
                let s = Stroke::new(1.1, fg);
                match kind {
                    "min" => {
                        painter.line_segment([c + vec2(-5.0, 0.0), c + vec2(5.0, 0.0)], s);
                    }
                    "max" => {
                        painter.rect_stroke(
                            Rect::from_center_size(c, vec2(10.0, 10.0)),
                            CornerRadius::same(1),
                            s,
                            StrokeKind::Inside,
                        );
                    }
                    _ => {
                        painter.line_segment([c + vec2(-4.5, -4.5), c + vec2(4.5, 4.5)], s);
                        painter.line_segment([c + vec2(4.5, -4.5), c + vec2(-4.5, 4.5)], s);
                    }
                }
            }

            if clicked {
                match kind {
                    "min" => ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true)),
                    "max" => ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized)),
                    "close" => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                    _ => {}
                }
            }
        }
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

        ui.label(semibold("HOSTING", 10.0, Palette::TEXT_MUTED));
        ui.add_space(5.0);

        nav_item(
            ui,
            IconKind::Server,
            "Local Server",
            (ready_slots > 0).then(|| (ready_slots.to_string(), Palette::GREEN)),
            self.nav == NavTab::Server,
            || self.nav = NavTab::Server,
        );
        nav_item(
            ui,
            IconKind::Models,
            "Models & Hub",
            if active_dl > 0 {
                Some((format!("{active_dl}↓"), Palette::ACCENT))
            } else if !self.local_models.is_empty() {
                Some((self.local_models.len().to_string(), Palette::TEXT_SECONDARY))
            } else {
                None
            },
            self.nav == NavTab::Models,
            || self.nav = NavTab::Models,
        );
        nav_item(
            ui,
            IconKind::Hardware,
            "Hardware & Runtime",
            if self.runtime_binary.is_none() {
                Some(("!".to_string(), Palette::AMBER))
            } else {
                None
            },
            self.nav == NavTab::Hardware,
            || self.nav = NavTab::Hardware,
        );

        ui.add_space(14.0);
        ui.separator();
        ui.add_space(10.0);
        ui.label(semibold("UTILITY", 10.0, Palette::TEXT_MUTED));
        ui.add_space(5.0);

        nav_item(
            ui,
            IconKind::Playground,
            "Quick Playground",
            None,
            self.nav == NavTab::Playground,
            || self.nav = NavTab::Playground,
        );

        // Bottom hardware & runtime status card
        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            egui::Frame::NONE
                .fill(Palette::BG_SURFACE)
                .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 9))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let backend = self
                        .runtime_binary
                        .as_ref()
                        .map(|b| b.backend)
                        .unwrap_or_else(|| {
                            self.hardware.resolve_backend(self.config.backend_preference)
                        });
                    let gpu_name = self
                        .hardware
                        .primary_gpu()
                        .map(|g| g.name.as_str())
                        .unwrap_or("CPU Only");
                    ui.label(
                        RichText::new(gpu_name)
                            .color(Palette::TEXT_PRIMARY)
                            .size(11.5),
                    );
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        let dot_col = if self.runtime_binary.is_some() {
                            Palette::GREEN
                        } else {
                            Palette::AMBER
                        };
                        let (dr, _) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                        ui.painter().circle_filled(dr.center(), 3.2, dot_col);
                        ui.label(mono(
                            format!(
                                "{} · {}",
                                backend.short_name().to_uppercase(),
                                if self.runtime_binary.is_some() {
                                    "Ready"
                                } else {
                                    "Not installed"
                                }
                            ),
                            10.5,
                            if self.runtime_binary.is_some() {
                                Palette::ACCENT
                            } else {
                                Palette::AMBER
                            },
                        ));
                    });
                });
        });
    }
}

fn format_gib_short(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.1}G", b / GIB)
    } else {
        format!("{:.0}M", b / MIB)
    }
}

fn nav_item(
    ui: &mut Ui,
    icon: IconKind,
    label: &str,
    pill: Option<(String, Color32)>,
    active: bool,
    mut on_click: impl FnMut(),
) {
    let fill = if active {
        Palette::BG_ELEVATED
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if active {
        Stroke::new(1.0, Palette::BORDER)
    } else {
        Stroke::NONE
    };

    let inner_resp = egui::Frame::NONE
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let (icon_rect, _) = ui.allocate_exact_size(vec2(15.0, 15.0), Sense::hover());
                draw_icon(
                    ui.painter(),
                    icon_rect.center(),
                    14.0,
                    icon,
                    if active {
                        Palette::ACCENT
                    } else {
                        Palette::TEXT_MUTED
                    },
                );
                ui.label(semibold(
                    label,
                    12.5,
                    if active {
                        Palette::TEXT_PRIMARY
                    } else {
                        Palette::TEXT_SECONDARY
                    },
                ));

                if let Some((text, col)) = pill {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        egui::Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(
                                col.r(),
                                col.g(),
                                col.b(),
                                32,
                            ))
                            .stroke(Stroke::new(1.0, col.linear_multiply(0.45)))
                            .corner_radius(CornerRadius::same(9))
                            .inner_margin(Margin::symmetric(6, 1))
                            .show(ui, |ui| {
                                ui.label(semibold(text, 10.0, col));
                            });
                    });
                }
            });
        });

    let rect = inner_resp.response.rect;
    if active {
        // Crisp 3px accent bar on left edge of active nav item.
        ui.painter().rect_filled(
            Rect::from_min_max(
                pos2(rect.left() + 1.0, rect.top() + 7.0),
                pos2(rect.left() + 4.0, rect.bottom() - 7.0),
            ),
            CornerRadius::same(2),
            Palette::ACCENT,
        );
    }

    if inner_resp.response.interact(Sense::click()).clicked() {
        on_click();
    }
    ui.add_space(3.0);
}

impl eframe::App for EnifApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_backend();
        self.draw_ui(ui);
        ui.ctx()
            .request_repaint_after(Duration::from_millis(if self.playground_streaming {
                33
            } else {
                400
            }));
    }
}
