use eframe::egui::{self, Align, Button, Color32, Layout, RichText, ScrollArea, Stroke, Ui, vec2};
use enif_core::format_bytes;
use enif_runtime::SlotStatus;

use crate::app::{EnifApp, NavTab, SnippetLang};
use crate::backend::BackendCommand;
use crate::theme::{Palette, badge, card_frame, mono, semibold, subcard_frame};

pub fn draw(app: &mut EnifApp, ui: &mut Ui) {
    let total_w = ui.available_width();
    let gap = 10.0;
    let left_w = ((total_w - gap) * 0.58).max(340.0);
    let right_w = (total_w - gap - left_w).max(280.0);

    let top_h = 282.0;

    // Top control row: Loaded Model Slots (left) + Server Config & Snippets (right)
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = gap;

        ui.allocate_ui_with_layout(
            vec2(left_w, top_h),
            Layout::top_down(Align::Min),
            |ui| {
                draw_loaded_slots_card(app, ui, top_h);
            },
        );

        ui.allocate_ui_with_layout(
            vec2(right_w, top_h),
            Layout::top_down(Align::Min),
            |ui| {
                draw_server_config_card(app, ui, top_h);
            },
        );
    });

    ui.add_space(10.0);

    // Bottom full-width live request inspector
    draw_request_inspector(app, ui);
}

fn draw_loaded_slots_card(app: &mut EnifApp, ui: &mut Ui, height: f32) {
    card_frame().show(ui, |ui| {
        ui.set_min_height(height - 24.0);
        ui.set_width(ui.available_width());

        // Header + quick loader
        ui.horizontal(|ui| {
            ui.label(semibold("Loaded Model Slots", 14.5, Palette::TEXT_PRIMARY));
            let ready_count = app
                .slots
                .iter()
                .filter(|s| s.status == SlotStatus::Ready)
                .count();
            badge(
                ui,
                &format!("{ready_count} / {}", app.config.server.max_loaded_models),
                if ready_count > 0 {
                    Palette::GREEN
                } else {
                    Palette::TEXT_SECONDARY
                },
                if ready_count > 0 {
                    Palette::GREEN_BG
                } else {
                    Palette::BG_ELEVATED
                },
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !app.slots.is_empty()
                    && ui
                        .add(
                            Button::new(RichText::new("Unload All").color(Palette::RED).size(12.0))
                                .fill(Palette::RED_BG)
                                .stroke(Stroke::new(1.0, Palette::RED.linear_multiply(0.4))),
                        )
                        .clicked()
                {
                    app.send(BackendCommand::UnloadAll);
                }

                if ui.small_button("Browse Models").clicked() {
                    app.nav = NavTab::Models;
                }
            });
        });

        ui.add_space(6.0);

        // Quick-load dropdown bar
        ui.horizontal(|ui| {
            let selected_label = app
                .quick_load_model_id
                .as_deref()
                .unwrap_or("Select a local GGUF model to load...");
            let combo_w = (ui.available_width() - 90.0).max(160.0);

            egui::ComboBox::from_id_salt("quick_load_combo")
                .width(combo_w)
                .selected_text(truncate_str(selected_label, 48))
                .show_ui(ui, |ui| {
                    if app.local_models.is_empty() {
                        ui.label(
                            RichText::new("No local .gguf files found — open Models to download or import.")
                                .color(Palette::TEXT_MUTED),
                        );
                    } else {
                        for m in &app.local_models {
                            let label = format!(
                                "{}  [{} · {}]",
                                m.id,
                                m.quant_display(),
                                format_bytes(m.total_bytes)
                            );
                            if ui
                                .selectable_label(
                                    app.quick_load_model_id.as_deref() == Some(m.id.as_str()),
                                    label,
                                )
                                .clicked()
                            {
                                app.quick_load_model_id = Some(m.id.clone());
                            }
                        }
                    }
                });

            let can_load = app.quick_load_model_id.is_some();
            if ui
                .add_enabled(
                    can_load,
                    Button::new(semibold("Load", 12.5, Color32::WHITE))
                        .fill(Color32::from_rgb(2, 132, 199))
                        .min_size(vec2(76.0, 26.0)),
                )
                .clicked()
                && let Some(id) = app.quick_load_model_id.clone()
            {
                app.load_model_by_id(&id);
            }
        });

        ui.add_space(8.0);

        // Loaded slot list
        let mut unload_target: Option<String> = None;
        let mut edit_preset_for: Option<String> = None;

        ScrollArea::vertical()
            .id_salt("loaded_slots_scroll")
            .max_height((height - 102.0).max(110.0))
            .show(ui, |ui| {
                if app.slots.is_empty() {
                    subcard_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.vertical_centered(|ui| {
                            ui.add_space(16.0);
                            ui.label(semibold("No models loaded in VRAM", 13.5, Palette::TEXT_PRIMARY));
                            ui.add_space(4.0);
                            let hint = if app.config.server.jit_load {
                                "Pick a model above, or send an OpenAI API request with a local model ID to JIT auto-load."
                            } else {
                                "Pick a local GGUF model above or visit Models to pull one from Hugging Face."
                            };
                            ui.label(RichText::new(hint).color(Palette::TEXT_SECONDARY).size(12.0));
                            ui.add_space(16.0);
                        });
                    });
                } else {
                    for slot in &app.slots {
                        subcard_frame().show(ui, |ui| {
                            let card_w = ui.available_width();
                            ui.set_width(card_w);
                            let actions_w = 118.0;
                            let info_w = (card_w - actions_w - 8.0).max(160.0);
                            let max_id_chars = ((info_w - 135.0) / 7.2).max(14.0) as usize;

                            ui.horizontal(|ui| {
                                ui.allocate_ui_with_layout(
                                    vec2(info_w, 22.0),
                                    Layout::left_to_right(Align::Center),
                                    |ui| {
                                        let (dot_col, status_txt) = match &slot.status {
                                            SlotStatus::Ready => (Palette::GREEN, "READY"),
                                            SlotStatus::Loading => (Palette::AMBER, "LOADING"),
                                            SlotStatus::Unloading => {
                                                (Palette::TEXT_MUTED, "UNLOADING")
                                            }
                                            SlotStatus::Error(_) => (Palette::RED, "ERROR"),
                                        };
                                        badge(
                                            ui,
                                            status_txt,
                                            dot_col,
                                            match &slot.status {
                                                SlotStatus::Ready => Palette::GREEN_BG,
                                                SlotStatus::Loading => Palette::AMBER_BG,
                                                SlotStatus::Error(_) => Palette::RED_BG,
                                                SlotStatus::Unloading => Palette::BG_INPUT,
                                            },
                                        );
                                        ui.label(semibold(
                                            truncate_str(&slot.model_id, max_id_chars),
                                            13.0,
                                            Palette::TEXT_PRIMARY,
                                        ))
                                        .on_hover_text(&slot.model_id);
                                        badge(
                                            ui,
                                            &slot.backend.short_name().to_uppercase(),
                                            Palette::ACCENT,
                                            Palette::ACCENT_DIM,
                                        );
                                    },
                                );

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .add(
                                            Button::new(
                                                RichText::new("Unload")
                                                    .color(Palette::RED)
                                                    .size(11.5),
                                            )
                                            .fill(Palette::RED_BG),
                                        )
                                        .clicked()
                                    {
                                        unload_target = Some(slot.model_id.clone());
                                    }
                                    if ui.small_button("Preset").clicked() {
                                        edit_preset_for = Some(slot.model_id.clone());
                                    }
                                });
                            });

                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(mono(slot.preset.summary(), 11.5, Palette::TEXT_SECONDARY));
                                ui.label(RichText::new("·").color(Palette::TEXT_MUTED));
                                ui.label(mono(
                                    format!("Est. {}", format_bytes(slot.estimated_vram_bytes)),
                                    11.5,
                                    Palette::TEXT_PRIMARY,
                                ));
                                ui.label(RichText::new("·").color(Palette::TEXT_MUTED));
                                ui.label(mono(
                                    format!("{} reqs", slot.requests_served),
                                    11.5,
                                    Palette::TEXT_SECONDARY,
                                ));
                                ui.label(RichText::new("·").color(Palette::TEXT_MUTED));
                                ui.label(mono(
                                    format!(":{}", slot.port),
                                    11.5,
                                    Palette::TEXT_MUTED,
                                ));
                            });
                        });
                        ui.add_space(5.0);
                    }
                }
            });

        if let Some(id) = unload_target {
            app.send(BackendCommand::UnloadModel(id));
        }
        if let Some(id) = edit_preset_for {
            app.selected_preset_target = Some(id);
            app.nav = NavTab::Hardware;
        }
    });
}

fn draw_server_config_card(app: &mut EnifApp, ui: &mut Ui, height: f32) {
    card_frame().show(ui, |ui| {
        ui.set_min_height(height - 24.0);
        ui.set_width(ui.available_width());

        ui.horizontal(|ui| {
            ui.label(semibold("API Server & Endpoints", 14.5, Palette::TEXT_PRIMARY));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.small_button("Apply & Restart").clicked() {
                    app.save_and_restart_server();
                }
            });
        });

        ui.add_space(6.0);

        // Host & Port row
        ui.horizontal(|ui| {
            ui.label(RichText::new("Bind").color(Palette::TEXT_SECONDARY).size(12.0));
            egui::ComboBox::from_id_salt("server_host_combo")
                .width(142.0)
                .selected_text(if app.config.server.host == "0.0.0.0" {
                    "0.0.0.0 (LAN)"
                } else {
                    "127.0.0.1 (Local)"
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut app.config.server.host,
                        "127.0.0.1".to_string(),
                        "127.0.0.1 (Local only)",
                    );
                    ui.selectable_value(
                        &mut app.config.server.host,
                        "0.0.0.0".to_string(),
                        "0.0.0.0 (All interfaces / LAN)",
                    );
                });

            ui.label(RichText::new("Port").color(Palette::TEXT_SECONDARY).size(12.0));
            ui.add(
                egui::DragValue::new(&mut app.config.server.port)
                    .range(1024..=65535)
                    .speed(1),
            );
        });

        ui.add_space(4.0);

        // Toggles row: CORS + JIT + Idle TTL
        ui.horizontal(|ui| {
            if ui
                .checkbox(&mut app.config.server.cors_enabled, "CORS")
                .changed()
            {
                app.save_config();
            }
            if ui
                .checkbox(&mut app.config.server.jit_load, "JIT Load")
                .on_hover_text("Auto-load a local model when requested by API clients")
                .changed()
            {
                app.save_config();
            }

            ui.add_space(4.0);
            ui.label(RichText::new("Idle TTL").color(Palette::TEXT_SECONDARY).size(12.0));
            let ttl_label = format_ttl(app.config.server.idle_ttl_secs);
            egui::ComboBox::from_id_salt("idle_ttl_combo")
                .width(76.0)
                .selected_text(ttl_label)
                .show_ui(ui, |ui| {
                    for (secs, label) in [
                        (0, "Off"),
                        (300, "5 min"),
                        (900, "15 min"),
                        (1800, "30 min"),
                        (3600, "60 min"),
                    ] {
                        if ui
                            .selectable_value(&mut app.config.server.idle_ttl_secs, secs, label)
                            .changed()
                        {
                            app.save_config();
                        }
                    }
                });
        });

        ui.add_space(4.0);

        // Optional API Key row
        ui.horizontal(|ui| {
            ui.label(RichText::new("API Key").color(Palette::TEXT_SECONDARY).size(12.0));
            let key_buf = app.config.server.api_key.get_or_insert_with(String::new);
            let te = egui::TextEdit::singleline(key_buf)
                .password(!app.show_api_key)
                .hint_text("Optional Bearer key (off when empty)")
                .desired_width((ui.available_width() - 62.0).max(120.0));
            if ui.add(te).changed() {
                app.save_config();
            }
            if ui
                .small_button(if app.show_api_key { "Hide" } else { "Show" })
                .clicked()
            {
                app.show_api_key = !app.show_api_key;
            }
        });

        ui.add_space(8.0);

        // Copy-as-curl / Python quick snippet box
        ui.horizontal(|ui| {
            ui.label(semibold("Quick Client Snippet", 12.0, Palette::TEXT_SECONDARY));
            if ui
                .selectable_label(app.snippet_lang == SnippetLang::Curl, "curl")
                .clicked()
            {
                app.snippet_lang = SnippetLang::Curl;
            }
            if ui
                .selectable_label(app.snippet_lang == SnippetLang::Python, "Python")
                .clicked()
            {
                app.snippet_lang = SnippetLang::Python;
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let snippet = build_client_snippet(app);
                if ui.small_button("Copy").clicked() {
                    ui.ctx().copy_text(snippet);
                    app.push_toast("Copied API snippet to clipboard", false);
                }
            });
        });

        let snippet = build_client_snippet(app);
        egui::Frame::NONE
            .fill(Palette::BG_INPUT)
            .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
            .corner_radius(6)
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ScrollArea::horizontal()
                    .id_salt("snippet_scroll")
                    .max_height(74.0)
                    .show(ui, |ui| {
                        ui.label(mono(snippet, 11.0, Palette::TEXT_SECONDARY));
                    });
            });
    });
}

fn draw_request_inspector(app: &mut EnifApp, ui: &mut Ui) {
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        let avail_h = ui.available_height().max(220.0);
        ui.set_min_height(avail_h);

        // Inspector header bar
        ui.horizontal(|ui| {
            ui.label(semibold("Live Request Inspector", 14.5, Palette::TEXT_PRIMARY));
            badge(
                ui,
                &format!("{} requests", app.request_logs.len()),
                Palette::TEXT_SECONDARY,
                Palette::BG_ELEVATED,
            );

            // Compute average tok/s over recent successful requests
            let tps_vals: Vec<f64> = app
                .request_logs
                .iter()
                .filter_map(|l| l.tokens_per_sec)
                .collect();
            if !tps_vals.is_empty() {
                let avg = tps_vals.iter().sum::<f64>() / tps_vals.len() as f64;
                badge(
                    ui,
                    &format!("Avg {avg:.1} tok/s"),
                    Palette::ACCENT,
                    Palette::ACCENT_DIM,
                );
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.small_button("Clear").clicked() {
                    app.selected_log_id = None;
                    app.send(BackendCommand::ClearRequestLogs);
                }
                ui.add(
                    egui::TextEdit::singleline(&mut app.log_filter)
                        .hint_text("Filter by model or path...")
                        .desired_width(210.0),
                );
            });
        });

        ui.add_space(6.0);

        let filter_lower = app.log_filter.trim().to_ascii_lowercase();
        let filtered: Vec<_> = app
            .request_logs
            .iter()
            .filter(|e| {
                filter_lower.is_empty()
                    || e.model.to_ascii_lowercase().contains(&filter_lower)
                    || e.path.to_ascii_lowercase().contains(&filter_lower)
            })
            .cloned()
            .collect();

        let selected = app
            .selected_log_id
            .and_then(|id| filtered.iter().find(|e| e.id == id))
            .or_else(|| filtered.first())
            .cloned();

        let body_w = ui.available_width();
        let show_detail = selected.is_some() && body_w >= 860.0;
        let table_w = if show_detail {
            (body_w - 10.0) * 0.64
        } else {
            body_w
        };
        let detail_w = (body_w - 10.0 - table_w).max(240.0);
        let list_h = (avail_h - 46.0).max(160.0);

        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;

            // Left: Request table
            ui.allocate_ui_with_layout(
                vec2(table_w, list_h),
                Layout::top_down(Align::Min),
                |ui| {
                    // Column headers
                    egui::Frame::NONE
                        .fill(Palette::BG_ELEVATED)
                        .corner_radius(4)
                        .inner_margin(egui::Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.add_sized(
                                    vec2(62.0, 14.0),
                                    egui::Label::new(semibold("TIME", 10.5, Palette::TEXT_MUTED)),
                                );
                                ui.add_sized(
                                    vec2(46.0, 14.0),
                                    egui::Label::new(semibold("CODE", 10.5, Palette::TEXT_MUTED)),
                                );
                                ui.add_sized(
                                    vec2(146.0, 14.0),
                                    egui::Label::new(semibold("ENDPOINT", 10.5, Palette::TEXT_MUTED)),
                                );
                                ui.add_sized(
                                    vec2(140.0, 14.0),
                                    egui::Label::new(semibold("MODEL", 10.5, Palette::TEXT_MUTED)),
                                );
                                ui.add_sized(
                                    vec2(64.0, 14.0),
                                    egui::Label::new(semibold("TTFT", 10.5, Palette::TEXT_MUTED)),
                                );
                                ui.add_sized(
                                    vec2(76.0, 14.0),
                                    egui::Label::new(semibold("SPEED", 10.5, Palette::TEXT_MUTED)),
                                );
                                ui.label(semibold("TOKENS", 10.5, Palette::TEXT_MUTED));
                            });
                        });

                    ui.add_space(4.0);

                    ScrollArea::vertical()
                        .id_salt("req_log_table_scroll")
                        .max_height((list_h - 32.0).max(120.0))
                        .show(ui, |ui| {
                            if filtered.is_empty() {
                                ui.add_space(24.0);
                                ui.vertical_centered(|ui| {
                                    ui.label(
                                        RichText::new("Waiting for incoming API requests...")
                                            .color(Palette::TEXT_MUTED),
                                    );
                                    ui.label(mono(
                                        format!(
                                            "POST {}/chat/completions  |  POST {}/embeddings",
                                            app.active_endpoint_v1(),
                                            app.active_endpoint_v1()
                                        ),
                                        11.5,
                                        Palette::TEXT_MUTED,
                                    ));
                                });
                            } else {
                                for entry in &filtered {
                                    let is_selected =
                                        selected.as_ref().is_some_and(|s| s.id == entry.id);
                                    let row_bg = if is_selected {
                                        Palette::ACCENT_DIM.linear_multiply(0.55)
                                    } else {
                                        Palette::BG_INPUT
                                    };

                                    let resp = egui::Frame::NONE
                                        .fill(row_bg)
                                        .stroke(Stroke::new(
                                            1.0,
                                            if is_selected {
                                                Palette::ACCENT
                                            } else {
                                                Palette::BORDER_SUBTLE
                                            },
                                        ))
                                        .corner_radius(5)
                                        .inner_margin(egui::Margin::symmetric(8, 5))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            ui.horizontal(|ui| {
                                                ui.add_sized(
                                                    vec2(62.0, 16.0),
                                                    egui::Label::new(mono(
                                                        entry.timestamp.format("%H:%M:%S").to_string(),
                                                        11.5,
                                                        Palette::TEXT_SECONDARY,
                                                    )),
                                                );

                                                let status_col = if entry.status < 300 {
                                                    Palette::GREEN
                                                } else if entry.status < 500 {
                                                    Palette::AMBER
                                                } else {
                                                    Palette::RED
                                                };
                                                ui.add_sized(
                                                    vec2(46.0, 16.0),
                                                    egui::Label::new(mono(
                                                        entry.status.to_string(),
                                                        11.5,
                                                        status_col,
                                                    )),
                                                );

                                                ui.add_sized(
                                                    vec2(146.0, 16.0),
                                                    egui::Label::new(mono(
                                                        truncate_str(&entry.path, 20),
                                                        11.5,
                                                        Palette::TEXT_PRIMARY,
                                                    )),
                                                );

                                                ui.add_sized(
                                                    vec2(140.0, 16.0),
                                                    egui::Label::new(mono(
                                                        truncate_str(&entry.model, 19),
                                                        11.5,
                                                        Palette::ACCENT,
                                                    )),
                                                );

                                                let ttft = entry
                                                    .ttft_ms
                                                    .map(|ms| format!("{ms}ms"))
                                                    .unwrap_or_else(|| "—".into());
                                                ui.add_sized(
                                                    vec2(64.0, 16.0),
                                                    egui::Label::new(mono(
                                                        ttft,
                                                        11.5,
                                                        Palette::TEXT_SECONDARY,
                                                    )),
                                                );

                                                let tps = entry
                                                    .tokens_per_sec
                                                    .map(|t| format!("{t:.1} t/s"))
                                                    .unwrap_or_else(|| "—".into());
                                                ui.add_sized(
                                                    vec2(76.0, 16.0),
                                                    egui::Label::new(mono(
                                                        tps,
                                                        11.5,
                                                        Palette::GREEN,
                                                    )),
                                                );

                                                let toks = match (
                                                    entry.prompt_tokens,
                                                    entry.completion_tokens,
                                                ) {
                                                    (Some(p), Some(c)) => format!("{p}→{c}"),
                                                    (None, Some(c)) => format!("{c}"),
                                                    _ => format!("{}ms", entry.duration_ms),
                                                };
                                                ui.label(mono(toks, 11.5, Palette::TEXT_SECONDARY));
                                            });
                                        })
                                        .response
                                        .interact(egui::Sense::click());

                                    if resp.clicked() {
                                        app.selected_log_id = Some(entry.id);
                                    }
                                    ui.add_space(3.0);
                                }
                            }
                        });
                },
            );

            // Right: Selected request detail inspector
            if show_detail && let Some(entry) = selected {
                ui.allocate_ui_with_layout(
                    vec2(detail_w, list_h),
                    Layout::top_down(Align::Min),
                    |ui| {
                        subcard_frame().show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.set_min_height((list_h - 16.0).max(120.0));

                            ui.horizontal(|ui| {
                                ui.label(semibold("Request Detail", 12.5, Palette::TEXT_PRIMARY));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if entry.streaming {
                                        badge(ui, "SSE", Palette::ACCENT, Palette::ACCENT_DIM);
                                    }
                                    ui.label(mono(
                                        format!("{}ms total", entry.duration_ms),
                                        11.0,
                                        Palette::TEXT_SECONDARY,
                                    ));
                                });
                            });
                            ui.separator();

                            ScrollArea::vertical()
                                .id_salt("req_detail_scroll")
                                .max_height((list_h - 56.0).max(90.0))
                                .show(ui, |ui| {
                                    ui.label(semibold("PROMPT PREVIEW", 10.5, Palette::TEXT_MUTED));
                                    ui.label(mono(
                                        if entry.request_preview.is_empty() {
                                            "(empty)"
                                        } else {
                                            &entry.request_preview
                                        },
                                        11.5,
                                        Palette::TEXT_PRIMARY,
                                    ));

                                    ui.add_space(8.0);
                                    ui.label(semibold("RESPONSE PREVIEW", 10.5, Palette::TEXT_MUTED));
                                    ui.label(mono(
                                        if entry.response_preview.is_empty() {
                                            "(no text output)"
                                        } else {
                                            &entry.response_preview
                                        },
                                        11.5,
                                        Palette::TEXT_SECONDARY,
                                    ));

                                    if let Some(err) = &entry.error {
                                        ui.add_space(8.0);
                                        ui.label(semibold("ERROR", 10.5, Palette::RED));
                                        ui.label(mono(err, 11.5, Palette::RED));
                                    }
                                });
                        });
                    },
                );
            }
        });
    });
}

fn build_client_snippet(app: &EnifApp) -> String {
    let endpoint = app.active_endpoint_v1();
    let model = app
        .slots
        .first()
        .map(|s| s.model_id.as_str())
        .or_else(|| app.local_models.first().map(|m| m.id.as_str()))
        .unwrap_or("local-model");
    let key = app
        .config
        .server
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty());

    match app.snippet_lang {
        SnippetLang::Curl => {
            let auth = key
                .map(|k| format!(" \\\n  -H \"Authorization: Bearer {k}\""))
                .unwrap_or_default();
            format!(
                "curl {endpoint}/chat/completions \\\n  -H \"Content-Type: application/json\"{auth} \\\n  -d '{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello\"}}]}}'"
            )
        }
        SnippetLang::Python => {
            let api_key = key.unwrap_or("enif-local");
            format!(
                "from openai import OpenAI\nclient = OpenAI(base_url=\"{endpoint}\", api_key=\"{api_key}\")\nresp = client.chat.completions.create(model=\"{model}\", messages=[{{\"role\":\"user\",\"content\":\"Hello\"}}])"
            )
        }
    }
}

fn format_ttl(secs: u64) -> &'static str {
    match secs {
        0 => "Off",
        300 => "5 min",
        900 => "15 min",
        1800 => "30 min",
        3600 => "60 min",
        _ => "Custom",
    }
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
