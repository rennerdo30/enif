use eframe::egui::{
    self, Align, Button, Color32, CornerRadius, Layout, Margin, ProgressBar, RichText, ScrollArea,
    Stroke, Ui, vec2,
};
use enif_core::{VramFitLevel, estimate_vram_fit, format_bytes, format_params};
use enif_hf::DownloadStatus;

use crate::app::{EnifApp, ModelsSubTab, NavTab};
use crate::backend::BackendCommand;
use crate::theme::{Palette, badge, fit_badge, mono, semibold, subcard_frame};
use crate::widgets::{
    primary_button, section_card, segmented_control, segmented_memory_bar, subtle_button,
};

pub fn draw(app: &mut EnifApp, ui: &mut Ui) {
    // Sub-navigation + local storage action header
    section_card(ui, None, |ui| {
        ui.horizontal(|ui| {
            let active_dl = app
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

            let local_lbl = format!("Local Library ({})", app.local_models.len());
            let dl_lbl = if active_dl > 0 {
                format!("Downloads ({active_dl} active)")
            } else {
                format!("Downloads ({})", app.downloads.len())
            };
            segmented_control(
                ui,
                &mut app.models_subtab,
                &[
                    (ModelsSubTab::Local, local_lbl.as_str()),
                    (ModelsSubTab::Discover, "Discover (Hugging Face)"),
                    (ModelsSubTab::Downloads, dl_lbl.as_str()),
                ],
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if subtle_button(ui, "Rescan").clicked() {
                    app.send(BackendCommand::RescanModels(app.config.clone()));
                }
                if subtle_button(ui, "Add Folder…").clicked()
                    && let Some(dir) = rfd::FileDialog::new().pick_folder()
                    && !app.config.all_model_dirs().contains(&dir)
                {
                    app.config.extra_model_dirs.push(dir);
                    app.save_config();
                    app.send(BackendCommand::RescanModels(app.config.clone()));
                    app.push_toast("Added model folder and rescanned", false);
                }
                if subtle_button(ui, "Import .gguf…").clicked()
                    && let Some(file) = rfd::FileDialog::new()
                        .add_filter("GGUF Model", &["gguf"])
                        .pick_file()
                {
                    app.send(BackendCommand::ImportModel {
                        source: file,
                        copy: false,
                        config: app.config.clone(),
                    });
                }
            });
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Storage Directory:").color(Palette::TEXT_MUTED).size(11.5));
            ui.label(mono(
                app.config.models_dir.display().to_string(),
                11.5,
                Palette::TEXT_SECONDARY,
            ));
            if !app.config.extra_model_dirs.is_empty() {
                badge(
                    ui,
                    &format!("+{} linked folder(s)", app.config.extra_model_dirs.len()),
                    Palette::TEXT_SECONDARY,
                    Palette::BG_ELEVATED,
                );
            }
        });
    });

    ui.add_space(10.0);

    match app.models_subtab {
        ModelsSubTab::Local => draw_local_library(app, ui),
        ModelsSubTab::Discover => draw_hf_discover(app, ui),
        ModelsSubTab::Downloads => draw_downloads(app, ui),
    }
}

fn draw_local_library(app: &mut EnifApp, ui: &mut Ui) {
    let avail_h = ui.available_height().max(320.0);
    section_card(ui, Some(avail_h), |ui| {
        ui.horizontal(|ui| {
            ui.label(semibold("Installed GGUF Models", 14.0, Palette::TEXT_PRIMARY));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut app.local_model_filter)
                        .hint_text("Filter models by name, quant, arch…")
                        .desired_width(270.0),
                );
            });
        });

        ui.add_space(10.0);

        let filter = app.local_model_filter.trim().to_ascii_lowercase();
        let filtered: Vec<_> = app
            .local_models
            .iter()
            .filter(|m| {
                filter.is_empty()
                    || m.id.to_ascii_lowercase().contains(&filter)
                    || m.architecture().to_ascii_lowercase().contains(&filter)
                    || m.quant_display().to_ascii_lowercase().contains(&filter)
            })
            .cloned()
            .collect();

        if filtered.is_empty() {
            subcard_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    ui.add_space(32.0);
                    ui.label(semibold("No local GGUF models found", 14.5, Palette::TEXT_PRIMARY));
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("Download quantized GGUF models from Hugging Face Hub or link existing .gguf folders with zero lock-in.")
                            .color(Palette::TEXT_SECONDARY),
                    );
                    ui.add_space(14.0);
                    if primary_button(ui, "Discover on Hugging Face", vec2(180.0, 30.0)).clicked() {
                        app.models_subtab = ModelsSubTab::Discover;
                    }
                    ui.add_space(28.0);
                });
            });
            return;
        }

        let mut load_id: Option<String> = None;
        let mut unload_id: Option<String> = None;
        let mut preset_id: Option<String> = None;
        let total_vram = app.hardware.total_vram_bytes();
        let total_ram = app.hardware.ram_total_bytes;

        ScrollArea::vertical()
            .id_salt("local_models_scroll")
            .show(ui, |ui| {
                for m in &filtered {
                    let is_loaded = app.slots.iter().any(|s| s.model_id == m.id);
                    let preset = app.config.preset_for(&m.id);
                    let fit = estimate_vram_fit(
                        m.total_bytes,
                        m.metadata.as_ref(),
                        &preset,
                        total_vram,
                        total_ram,
                    );
                    let fit_col = fit_color(fit.fit);

                    subcard_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.label(semibold(&m.id, 13.5, Palette::TEXT_PRIMARY));
                                    badge(ui, m.quant_display(), Palette::ACCENT, Palette::ACCENT_DIM);
                                    fit_badge(ui, fit.fit);
                                    if m.is_embedding() {
                                        badge(ui, "EMBED", Palette::PURPLE, Palette::PURPLE_BG);
                                    }
                                    if m.supports_vision() {
                                        badge(ui, "VISION", Palette::PURPLE, Palette::PURPLE_BG);
                                    }
                                    if is_loaded {
                                        badge(ui, "LOADED", Palette::GREEN_BRIGHT, Palette::GREEN_BG);
                                    }
                                });
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    let params = m
                                        .parameter_count()
                                        .map(format_params)
                                        .unwrap_or_else(|| "—".into());
                                    let ctx = m
                                        .context_length()
                                        .map(|c| format!("{}K max ctx", c / 1024))
                                        .unwrap_or_else(|| "—".into());
                                    let layers = m
                                        .block_count()
                                        .map(|l| format!("{l} layers"))
                                        .unwrap_or_else(|| "—".into());
                                    ui.label(mono(
                                        format!(
                                            "{} · {} · {} · {} · Disk {} · Est. VRAM {}",
                                            m.architecture(),
                                            params,
                                            layers,
                                            ctx,
                                            format_bytes(m.total_bytes),
                                            format_bytes(fit.total_required_bytes)
                                        ),
                                        11.0,
                                        Palette::TEXT_SECONDARY,
                                    ));
                                });
                                if total_vram > 0 {
                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        let pct = (fit.total_required_bytes as f64
                                            / total_vram as f64)
                                            * 100.0;
                                        ui.allocate_ui(vec2(170.0, 8.0), |ui| {
                                            segmented_memory_bar(
                                                ui,
                                                &[(fit.total_required_bytes, fit_col, "Model")],
                                                total_vram,
                                                5.5,
                                            );
                                        });
                                        ui.label(mono(
                                            format!("{pct:.0}% of GPU VRAM"),
                                            10.5,
                                            Palette::TEXT_MUTED,
                                        ));
                                    });
                                }
                            });

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if is_loaded {
                                    if ui
                                        .add(
                                            Button::new(
                                                semibold("Unload", 12.0, Palette::RED),
                                            )
                                            .fill(Palette::RED_BG)
                                            .stroke(Stroke::new(
                                                1.0,
                                                Palette::RED.linear_multiply(0.45),
                                            ))
                                            .corner_radius(CornerRadius::same(7))
                                            .min_size(vec2(78.0, 28.0)),
                                        )
                                        .clicked()
                                    {
                                        unload_id = Some(m.id.clone());
                                    }
                                } else {
                                    let label = if app.runtime_binary.is_none() {
                                        "Install & Load"
                                    } else {
                                        "Load"
                                    };
                                    let w = if app.runtime_binary.is_none() {
                                        114.0
                                    } else {
                                        76.0
                                    };
                                    if primary_button(ui, label, vec2(w, 28.0)).clicked() {
                                        load_id = Some(m.id.clone());
                                    }
                                }

                                if subtle_button(ui, "Preset").clicked() {
                                    preset_id = Some(m.id.clone());
                                }
                            });
                        });
                    });
                    ui.add_space(7.0);
                }
            });

        if let Some(id) = load_id {
            app.load_model_by_id(&id);
        }
        if let Some(id) = unload_id {
            app.send(BackendCommand::UnloadModel(id));
        }
        if let Some(id) = preset_id {
            app.selected_preset_target = Some(id);
            app.nav = NavTab::Hardware;
        }
    });
}

fn draw_hf_discover(app: &mut EnifApp, ui: &mut Ui) {
    let avail_h = ui.available_height().max(340.0);
    section_card(ui, Some(avail_h), |ui| {
        // Search hero bar
        ui.horizontal(|ui| {
            let search_resp = ui.add(
                egui::TextEdit::singleline(&mut app.hf_query)
                    .hint_text("Search Hugging Face GGUF models or paste org/repo (e.g. bartowski/Llama-3.2-3B-Instruct-GGUF)")
                    .desired_width((ui.available_width() - 98.0).max(220.0)),
            );
            let submit = (search_resp.lost_focus()
                && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                || primary_button(ui, "Search", vec2(88.0, 28.0)).clicked();
            if submit {
                app.trigger_hf_search();
            }
        });

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Popular families:").color(Palette::TEXT_MUTED).size(11.5));
            for chip in [
                "Qwen2.5-Coder",
                "Llama-3.3",
                "DeepSeek-R1",
                "Gemma-3",
                "Mistral-Small",
                "nomic-embed",
            ] {
                if subtle_button(ui, chip).clicked() {
                    app.hf_query = chip.to_string();
                    app.trigger_hf_search();
                }
            }
        });

        if let Some(err) = &app.hf_error {
            ui.add_space(4.0);
            ui.label(RichText::new(err).color(Palette::RED).size(12.0));
        }

        ui.add_space(10.0);

        let avail_w = ui.available_width();
        let pane_h = ui.available_height().max(240.0);
        let left_w = ((avail_w - 12.0) * 0.40).max(260.0);
        let right_w = (avail_w - 12.0 - left_w).max(300.0);
        let total_vram = app.hardware.total_vram_bytes();
        let total_ram = app.hardware.ram_total_bytes;

        let mut pick_repo: Option<String> = None;
        let mut start_dl: Option<enif_hf::HfGgufOption> = None;

        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;

            // Left: Repo list
            ui.allocate_ui_with_layout(
                vec2(left_w, pane_h),
                Layout::top_down(Align::Min),
                |ui| {
                    ui.label(semibold(
                        if app.hf_searching {
                            "Searching Hugging Face Hub…"
                        } else {
                            "Matching GGUF Repositories"
                        },
                        12.0,
                        Palette::TEXT_SECONDARY,
                    ));
                    ui.add_space(6.0);

                    ScrollArea::vertical()
                        .id_salt("hf_repo_list_scroll")
                        .max_height((pane_h - 24.0).max(160.0))
                        .show(ui, |ui| {
                            if app.hf_results.is_empty() && !app.hf_searching {
                                ui.label(
                                    RichText::new("Search by model family or paste an exact org/repo above.")
                                        .color(Palette::TEXT_MUTED),
                                );
                            }
                            for repo in &app.hf_results {
                                let selected =
                                    app.hf_selected_repo.as_deref() == Some(repo.id.as_str());
                                let resp = egui::Frame::NONE
                                    .fill(if selected {
                                        Palette::ACCENT_DIM.linear_multiply(0.6)
                                    } else {
                                        Palette::BG_ELEVATED
                                    })
                                    .stroke(Stroke::new(
                                        1.0,
                                        if selected {
                                            Palette::ACCENT
                                        } else {
                                            Palette::BORDER_SUBTLE
                                        },
                                    ))
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(Margin::symmetric(11, 8))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            ui.label(semibold(
                                                &repo.id,
                                                12.5,
                                                Palette::TEXT_PRIMARY,
                                            ));
                                            if repo.gated {
                                                badge(ui, "GATED", Palette::AMBER, Palette::AMBER_BG);
                                            }
                                        });
                                        ui.add_space(2.0);
                                        ui.label(mono(
                                            format!(
                                                "↓ {} downloads  ·  ♥ {} likes",
                                                format_count(repo.downloads),
                                                format_count(repo.likes)
                                            ),
                                            10.5,
                                            Palette::TEXT_SECONDARY,
                                        ));
                                    })
                                    .response
                                    .interact(egui::Sense::click());
                                if resp.clicked() {
                                    pick_repo = Some(repo.id.clone());
                                }
                                ui.add_space(5.0);
                            }
                        });
                },
            );

            // Right: GGUF Quantizations + pre-download VRAM fit bar
            ui.allocate_ui_with_layout(
                vec2(right_w, pane_h),
                Layout::top_down(Align::Min),
                |ui| {
                    let header = match &app.hf_selected_repo {
                        Some(repo) => format!("GGUF Quantizations — {repo}"),
                        None => "Select a repository to inspect GGUF quantizations".to_string(),
                    };
                    ui.label(semibold(header, 12.0, Palette::TEXT_SECONDARY));
                    ui.add_space(6.0);

                    ScrollArea::vertical()
                        .id_salt("hf_files_list_scroll")
                        .max_height((pane_h - 24.0).max(160.0))
                        .show(ui, |ui| {
                            if app.hf_loading_files {
                                ui.label(
                                    RichText::new("Fetching GGUF files from Hugging Face Hub…")
                                        .color(Palette::TEXT_SECONDARY),
                                );
                            } else if app.hf_selected_files.is_empty() {
                                subcard_frame().show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new("Select any repository on the left to inspect quantizations and pre-download VRAM fit.")
                                            .color(Palette::TEXT_MUTED),
                                    );
                                });
                            } else {
                                for opt in &app.hf_selected_files {
                                    let fit = opt.estimate_fit(
                                        &app.config.default_preset,
                                        total_vram,
                                        total_ram,
                                    );
                                    let fit_col = fit_color(fit.fit);

                                    subcard_frame().show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            ui.vertical(|ui| {
                                                ui.horizontal(|ui| {
                                                    let q = opt
                                                        .quant
                                                        .as_deref()
                                                        .unwrap_or(if opt.is_mmproj {
                                                            "MMPROJ"
                                                        } else {
                                                            "GGUF"
                                                        });
                                                    badge(
                                                        ui,
                                                        q,
                                                        if opt.is_mmproj {
                                                            Palette::PURPLE
                                                        } else {
                                                            Palette::ACCENT
                                                        },
                                                        if opt.is_mmproj {
                                                            Palette::PURPLE_BG
                                                        } else {
                                                            Palette::ACCENT_DIM
                                                        },
                                                    );
                                                    if !opt.is_mmproj {
                                                        fit_badge(ui, fit.fit);
                                                    }
                                                    ui.label(semibold(
                                                        &opt.display_name,
                                                        12.5,
                                                        Palette::TEXT_PRIMARY,
                                                    ));
                                                });
                                                ui.add_space(3.0);
                                                let shards = if opt.parts.len() > 1 {
                                                    format!(" · {} shards", opt.parts.len())
                                                } else {
                                                    String::new()
                                                };
                                                ui.horizontal(|ui| {
                                                    ui.label(mono(
                                                        format!(
                                                            "Size {} · Est. VRAM {}{shards}",
                                                            format_bytes(opt.total_bytes),
                                                            format_bytes(fit.total_required_bytes)
                                                        ),
                                                        10.5,
                                                        Palette::TEXT_SECONDARY,
                                                    ));
                                                    if total_vram > 0 && !opt.is_mmproj {
                                                        ui.allocate_ui(vec2(100.0, 8.0), |ui| {
                                                            segmented_memory_bar(
                                                                ui,
                                                                &[(
                                                                    fit.total_required_bytes,
                                                                    fit_col,
                                                                    "Est",
                                                                )],
                                                                total_vram,
                                                                5.0,
                                                            );
                                                        });
                                                    }
                                                });
                                            });

                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if primary_button(
                                                        ui,
                                                        "Download",
                                                        vec2(86.0, 27.0),
                                                    )
                                                    .clicked()
                                                    {
                                                        start_dl = Some(opt.clone());
                                                    }
                                                },
                                            );
                                        });
                                    });
                                    ui.add_space(5.0);
                                }
                            }
                        });
                },
            );
        });

        if let Some(repo) = pick_repo {
            app.select_hf_repo(repo);
        }
        if let Some(option) = start_dl {
            app.send(BackendCommand::StartDownload {
                option: option.clone(),
                models_dir: app.config.models_dir.clone(),
            });
            app.models_subtab = ModelsSubTab::Downloads;
            app.push_toast(format!("Started download: {}", option.display_name), false);
        }
    });
}

fn draw_downloads(app: &mut EnifApp, ui: &mut Ui) {
    let avail_h = ui.available_height().max(320.0);
    section_card(ui, Some(avail_h), |ui| {
        ui.horizontal(|ui| {
            ui.label(semibold("Download Queue", 14.0, Palette::TEXT_PRIMARY));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if subtle_button(ui, "Clear Finished").clicked() {
                    app.send(BackendCommand::ClearFinishedDownloads);
                }
            });
        });

        ui.add_space(10.0);

        if app.downloads.is_empty() {
            subcard_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    ui.add_space(28.0);
                    ui.label(
                        RichText::new("No active or recent downloads.")
                            .color(Palette::TEXT_MUTED),
                    );
                    ui.add_space(28.0);
                });
            });
            return;
        }

        let mut pause_id = None;
        let mut resume_id = None;
        let mut cancel_id = None;

        ScrollArea::vertical()
            .id_salt("downloads_scroll")
            .show(ui, |ui| {
                for dl in &app.downloads {
                    subcard_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(semibold(&dl.display_name, 13.0, Palette::TEXT_PRIMARY));
                            if let Some(q) = &dl.quant {
                                badge(ui, q, Palette::ACCENT, Palette::ACCENT_DIM);
                            }
                            let (st_label, fg, bg) = match &dl.status {
                                DownloadStatus::Queued => {
                                    ("QUEUED", Palette::TEXT_SECONDARY, Palette::BG_INPUT)
                                }
                                DownloadStatus::Downloading => {
                                    ("DOWNLOADING", Palette::ACCENT, Palette::ACCENT_DIM)
                                }
                                DownloadStatus::Paused => ("PAUSED", Palette::AMBER, Palette::AMBER_BG),
                                DownloadStatus::Verifying => {
                                    ("VERIFYING SHA256", Palette::PURPLE, Palette::PURPLE_BG)
                                }
                                DownloadStatus::Completed => {
                                    ("COMPLETED", Palette::GREEN_BRIGHT, Palette::GREEN_BG)
                                }
                                DownloadStatus::Cancelled => {
                                    ("CANCELLED", Palette::TEXT_MUTED, Palette::BG_INPUT)
                                }
                                DownloadStatus::Failed(_) => ("FAILED", Palette::RED, Palette::RED_BG),
                            };
                            badge(ui, st_label, fg, bg);

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                match &dl.status {
                                    DownloadStatus::Downloading | DownloadStatus::Queued => {
                                        if subtle_button(ui, "Cancel").clicked() {
                                            cancel_id = Some(dl.id);
                                        }
                                        if subtle_button(ui, "Pause").clicked() {
                                            pause_id = Some(dl.id);
                                        }
                                    }
                                    DownloadStatus::Paused | DownloadStatus::Failed(_) => {
                                        if subtle_button(ui, "Cancel").clicked() {
                                            cancel_id = Some(dl.id);
                                        }
                                        if primary_button(ui, "Resume", vec2(68.0, 24.0)).clicked() {
                                            resume_id = Some(dl.id);
                                        }
                                    }
                                    _ => {}
                                }
                            });
                        });

                        ui.add_space(6.0);
                        ui.add(
                            ProgressBar::new(dl.progress())
                                .desired_height(7.0)
                                .fill(if dl.status == DownloadStatus::Completed {
                                    Palette::GREEN
                                } else {
                                    Palette::ACCENT
                                }),
                        );
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(mono(
                                format!(
                                    "{} / {} ({:.1}%)",
                                    format_bytes(dl.downloaded_bytes),
                                    format_bytes(dl.total_bytes),
                                    dl.progress() * 100.0
                                ),
                                11.0,
                                Palette::TEXT_SECONDARY,
                            ));
                            if dl.speed_bytes_per_sec > 0 {
                                let remaining = dl.total_bytes.saturating_sub(dl.downloaded_bytes);
                                let eta_secs = remaining / dl.speed_bytes_per_sec.max(1);
                                ui.label(mono(
                                    format!(
                                        "· {}/s · ETA {}",
                                        format_bytes(dl.speed_bytes_per_sec),
                                        format_eta(eta_secs)
                                    ),
                                    11.0,
                                    Palette::ACCENT,
                                ));
                            }
                            if let DownloadStatus::Failed(err) = &dl.status {
                                ui.label(RichText::new(err).color(Palette::RED).size(11.5));
                            }
                        });
                    });
                    ui.add_space(6.0);
                }
            });

        if let Some(id) = pause_id {
            app.send(BackendCommand::PauseDownload(id));
        }
        if let Some(id) = resume_id {
            app.send(BackendCommand::ResumeDownload(id));
        }
        if let Some(id) = cancel_id {
            app.send(BackendCommand::CancelDownload(id));
        }
    });
}

fn fit_color(fit: VramFitLevel) -> Color32 {
    match fit {
        VramFitLevel::FullGpu => Palette::GREEN,
        VramFitLevel::PartialOffload => Palette::AMBER,
        VramFitLevel::TooLarge => Palette::RED,
        VramFitLevel::Unknown => Palette::TEXT_MUTED,
    }
}

fn format_eta(secs: u64) -> String {
    if secs >= 3600 {
        format!("{}h {}m", secs / 3600, (secs % 3600) / 60)
    } else if secs >= 60 {
        format!("{}m {}s", secs / 60, secs % 60)
    } else {
        format!("{secs}s")
    }
}

fn format_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}
