use eframe::egui::{
    self, Align, Button, Color32, CornerRadius, Layout, Margin, Rect, RichText, ScrollArea, Sense,
    Stroke, Ui, pos2, vec2,
};
use enif_core::format_bytes;
use enif_runtime::SlotStatus;

use crate::app::{EnifApp, NavTab, SnippetLang};
use crate::backend::BackendCommand;
use crate::theme::{Palette, badge, mono, semibold, subcard_frame};
use crate::widgets::{
    IconKind, kpi_tile, pill_toggle, primary_button, section_card, segmented_control,
    segmented_memory_bar, sparkline, subtle_button,
};

pub fn draw(app: &mut EnifApp, ui: &mut Ui) {
    let total_w = ui.available_width();
    let gap = 10.0;

    // 1. KPI Hero Strip (4 metric cards for instant 1-second situational awareness)
    draw_kpi_strip(app, ui, total_w, gap);
    ui.add_space(10.0);

    // 2. Main Control Row: Loaded Model Slots (left 54%) + API Server & Snippets (right 46%)
    let left_w = ((total_w - gap) * 0.54).max(320.0);
    let right_w = (total_w - gap - left_w).max(320.0);
    let top_h = 286.0;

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

    // 3. Full-width Live Request Inspector + Timing Breakdown Drawer
    draw_request_inspector(app, ui);
}

fn draw_kpi_strip(app: &EnifApp, ui: &mut Ui, total_w: f32, gap: f32) {
    let tile_w = ((total_w - gap * 3.0) / 4.0).max(160.0);

    let ready_count = app
        .slots
        .iter()
        .filter(|s| s.status == SlotStatus::Ready)
        .count();
    let tps_series: Vec<f64> = app
        .request_logs
        .iter()
        .rev()
        .filter_map(|l| l.tokens_per_sec)
        .collect();
    let avg_tps = if tps_series.is_empty() {
        None
    } else {
        Some(tps_series.iter().sum::<f64>() / tps_series.len() as f64)
    };
    let latest_ttft = app.request_logs.iter().find_map(|l| l.ttft_ms);

    let vram_total = app.hardware.total_vram_bytes();
    let vram_used = app.hardware.used_vram_bytes();
    let vram_pct = if vram_total > 0 {
        (vram_used as f64 / vram_total as f64) * 100.0
    } else {
        0.0
    };

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;

        // Tile 1: Server Status
        kpi_tile(
            ui,
            tile_w,
            IconKind::Server,
            "API SERVER",
            if app.server_running { "ONLINE" } else { "STOPPED" },
            &format!(
                "{}:{} · {}",
                app.config.server.host,
                app.config.server.port,
                if app.config.server.jit_load {
                    "JIT On"
                } else {
                    "JIT Off"
                }
            ),
            if app.server_running {
                Palette::GREEN
            } else {
                Palette::TEXT_MUTED
            },
            |ui| {
                let auth = app
                    .config
                    .server
                    .api_key
                    .as_deref()
                    .is_some_and(|k| !k.trim().is_empty());
                badge(
                    ui,
                    if auth { "KEY AUTH" } else { "OPEN" },
                    if auth {
                        Palette::AMBER
                    } else {
                        Palette::ACCENT
                    },
                    if auth {
                        Palette::AMBER_BG
                    } else {
                        Palette::ACCENT_DIM
                    },
                );
            },
        );

        // Tile 2: Loaded Slots
        let total_reqs: u64 = app.slots.iter().map(|s| s.requests_served).sum();
        kpi_tile(
            ui,
            tile_w,
            IconKind::Layers,
            "MODEL SLOTS",
            &format!("{ready_count} / {}", app.config.server.max_loaded_models),
            &format!(
                "{} local models · {total_reqs} reqs served",
                app.local_models.len()
            ),
            if ready_count > 0 {
                Palette::PURPLE
            } else {
                Palette::TEXT_SECONDARY
            },
            |ui| {
                // Slot indicator dots
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for i in 0..app.config.server.max_loaded_models.min(6) {
                        let col = if i < app.slots.len() {
                            Palette::SLOT_COLORS[i % Palette::SLOT_COLORS.len()]
                        } else {
                            Palette::BORDER
                        };
                        let (r, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                        ui.painter().circle_filled(r.center(), 3.6, col);
                    }
                });
            },
        );

        // Tile 3: Live Throughput + Sparkline
        let tps_big = avg_tps
            .map(|t| format!("{t:.1} t/s"))
            .unwrap_or_else(|| "—".into());
        let ttft_sub = latest_ttft
            .map(|ms| format!("Last TTFT {ms}ms · {} requests", app.request_logs.len()))
            .unwrap_or_else(|| format!("{} requests logged", app.request_logs.len()));
        kpi_tile(
            ui,
            tile_w,
            IconKind::Zap,
            "THROUGHPUT",
            &tps_big,
            &ttft_sub,
            Palette::ACCENT,
            |ui| {
                if tps_series.len() >= 2 {
                    sparkline(ui, &tps_series, Palette::ACCENT, vec2(74.0, 22.0));
                }
            },
        );

        // Tile 4: GPU VRAM Allocation + Segmented Bar
        let vram_big = if vram_total > 0 {
            format!("{vram_pct:.0}%")
        } else {
            "CPU".into()
        };
        let vram_sub = if vram_total > 0 {
            format!("{} / {}", format_bytes(vram_used), format_bytes(vram_total))
        } else {
            "No discrete GPU detected".into()
        };
        kpi_tile(
            ui,
            tile_w,
            IconKind::Gauge,
            "GPU VRAM",
            &vram_big,
            &vram_sub,
            if vram_pct > 85.0 {
                Palette::AMBER
            } else {
                Palette::GREEN
            },
            |ui| {
                if vram_total > 0 {
                    let mut segs: Vec<(u64, Color32, &str)> = app
                        .slots
                        .iter()
                        .enumerate()
                        .map(|(i, s)| {
                            (
                                s.estimated_vram_bytes,
                                Palette::SLOT_COLORS[i % Palette::SLOT_COLORS.len()],
                                s.model_id.as_str(),
                            )
                        })
                        .collect();
                    if segs.is_empty() && vram_used > 0 {
                        segs.push((vram_used, Palette::GREEN, "System"));
                    }
                    ui.allocate_ui(vec2(78.0, 12.0), |ui| {
                        segmented_memory_bar(ui, &segs, vram_total, 8.0);
                    });
                }
            },
        );
    });
}

fn draw_loaded_slots_card(app: &mut EnifApp, ui: &mut Ui, height: f32) {
    section_card(ui, Some(height), |ui| {
        ui.horizontal(|ui| {
            ui.label(semibold("Loaded Model Slots", 14.0, Palette::TEXT_PRIMARY));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !app.slots.is_empty()
                    && ui
                        .add(
                            Button::new(RichText::new("Unload All").color(Palette::RED).size(11.5))
                                .fill(Palette::RED_BG)
                                .stroke(Stroke::new(1.0, Palette::RED.linear_multiply(0.4)))
                                .corner_radius(CornerRadius::same(6)),
                        )
                        .clicked()
                {
                    app.send(BackendCommand::UnloadAll);
                }

                if subtle_button(ui, "Models & Hub").clicked() {
                    app.nav = NavTab::Models;
                }
            });
        });

        ui.add_space(8.0);

        // Quick-load model bar
        ui.horizontal(|ui| {
            let selected_label = app
                .quick_load_model_id
                .as_deref()
                .unwrap_or("Select a local GGUF model to load…");
            let load_btn_w = if app.runtime_binary.is_none() {
                118.0
            } else {
                82.0
            };
            let combo_w = (ui.available_width() - load_btn_w - 8.0).max(150.0);

            egui::ComboBox::from_id_salt("quick_load_combo")
                .width(combo_w)
                .selected_text(truncate_str(selected_label, 48))
                .show_ui(ui, |ui| {
                    if app.local_models.is_empty() {
                        ui.label(
                            RichText::new("No local .gguf files found — open Models & Hub to pull or import.")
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
            let btn_text = if app.runtime_binary.is_none() {
                "Install & Load"
            } else {
                "Load"
            };
            if ui
                .add_enabled(
                    can_load,
                    Button::new(semibold(btn_text, 12.0, Color32::WHITE))
                        .fill(Palette::ACCENT_SOLID)
                        .stroke(Stroke::new(1.0, Palette::ACCENT))
                        .corner_radius(CornerRadius::same(7))
                        .min_size(vec2(load_btn_w, 27.0)),
                )
                .clicked()
                && let Some(id) = app.quick_load_model_id.clone()
            {
                app.load_model_by_id(&id);
            }
        });

        ui.add_space(8.0);

        let mut unload_target: Option<String> = None;
        let mut edit_preset_for: Option<String> = None;

        ScrollArea::vertical()
            .id_salt("loaded_slots_scroll")
            .max_height((height - 108.0).max(110.0))
            .show(ui, |ui| {
                if app.slots.is_empty() {
                    subcard_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.vertical_centered(|ui| {
                            ui.add_space(22.0);
                            ui.label(semibold("No models loaded in VRAM", 13.5, Palette::TEXT_PRIMARY));
                            ui.add_space(4.0);
                            let hint = if app.runtime_binary.is_none() {
                                "Click Install & Load above — Enif will auto-install llama.cpp and spin up the model."
                            } else if app.config.server.jit_load {
                                "Pick a model above, or send an OpenAI API request with a local model ID to JIT auto-load."
                            } else {
                                "Pick a local GGUF model above or visit Models & Hub to pull one from Hugging Face."
                            };
                            ui.label(RichText::new(hint).color(Palette::TEXT_SECONDARY).size(12.0));
                            ui.add_space(22.0);
                        });
                    });
                } else {
                    for (idx, slot) in app.slots.iter().enumerate() {
                        let slot_accent = Palette::SLOT_COLORS[idx % Palette::SLOT_COLORS.len()];
                        let resp = subcard_frame().show(ui, |ui| {
                            let card_w = ui.available_width();
                            ui.set_width(card_w);
                            let actions_w = 122.0;
                            let info_w = (card_w - actions_w - 8.0).max(160.0);
                            let max_id_chars = ((info_w - 140.0) / 7.2).max(14.0) as usize;

                            ui.horizontal(|ui| {
                                ui.allocate_ui_with_layout(
                                    vec2(info_w, 22.0),
                                    Layout::left_to_right(Align::Center),
                                    |ui| {
                                        let (dot_col, status_txt) = match &slot.status {
                                            SlotStatus::Ready => (Palette::GREEN_BRIGHT, "READY"),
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
                                            .fill(Palette::RED_BG)
                                            .corner_radius(CornerRadius::same(6)),
                                        )
                                        .clicked()
                                    {
                                        unload_target = Some(slot.model_id.clone());
                                    }
                                    if subtle_button(ui, "Preset").clicked() {
                                        edit_preset_for = Some(slot.model_id.clone());
                                    }
                                });
                            });

                            ui.add_space(5.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(mono(slot.preset.summary(), 11.0, Palette::TEXT_SECONDARY));
                                ui.label(RichText::new("·").color(Palette::TEXT_MUTED));
                                ui.label(mono(
                                    format!("Est. {}", format_bytes(slot.estimated_vram_bytes)),
                                    11.0,
                                    Palette::TEXT_PRIMARY,
                                ));
                                ui.label(RichText::new("·").color(Palette::TEXT_MUTED));
                                ui.label(mono(
                                    format!("{} reqs", slot.requests_served),
                                    11.0,
                                    Palette::TEXT_SECONDARY,
                                ));
                                ui.label(RichText::new("·").color(Palette::TEXT_MUTED));
                                ui.label(mono(
                                    format!(":{}", slot.port),
                                    11.0,
                                    Palette::TEXT_MUTED,
                                ));
                            });
                        });

                        // Color-coded left slot stripe matching the GPU VRAM bar!
                        let r = resp.response.rect;
                        ui.painter().rect_filled(
                            Rect::from_min_max(
                                pos2(r.left() + 1.0, r.top() + 6.0),
                                pos2(r.left() + 4.0, r.bottom() - 6.0),
                            ),
                            CornerRadius::same(2),
                            slot_accent,
                        );
                        ui.add_space(6.0);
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
    section_card(ui, Some(height), |ui| {
        ui.horizontal(|ui| {
            ui.label(semibold("API Gateway & Snippets", 14.0, Palette::TEXT_PRIMARY));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if subtle_button(ui, "Apply & Restart").clicked() {
                    app.save_and_restart_server();
                }
            });
        });

        ui.add_space(8.0);

        // Bind segmented control + Port
        ui.horizontal(|ui| {
            let mut is_lan = app.config.server.host == "0.0.0.0";
            if segmented_control(ui, &mut is_lan, &[(false, "Localhost"), (true, "LAN 0.0.0.0")]) {
                app.config.server.host = if is_lan {
                    "0.0.0.0".to_string()
                } else {
                    "127.0.0.1".to_string()
                };
            }

            ui.add_space(6.0);
            ui.label(RichText::new("Port").color(Palette::TEXT_MUTED).size(11.5));
            ui.add(
                egui::DragValue::new(&mut app.config.server.port)
                    .range(1024..=65535)
                    .speed(1),
            );
        });

        ui.add_space(6.0);

        // Pill switches + Idle TTL (wraps cleanly on compact widths)
        let compact_card = ui.available_width() < 400.0;
        ui.horizontal(|ui| {
            if pill_toggle(ui, &mut app.config.server.cors_enabled, "CORS").changed() {
                app.save_config();
            }
            ui.add_space(6.0);
            if pill_toggle(ui, &mut app.config.server.jit_load, "JIT Load").changed() {
                app.save_config();
            }
            if !compact_card {
                ui.add_space(6.0);
                ui.label(RichText::new("TTL").color(Palette::TEXT_MUTED).size(11.0));
                let mut ttl = app.config.server.idle_ttl_secs;
                if segmented_control(
                    ui,
                    &mut ttl,
                    &[(0, "Off"), (300, "5m"), (1800, "30m"), (3600, "1h")],
                ) {
                    app.config.server.idle_ttl_secs = ttl;
                    app.save_config();
                }
            }
        });
        if compact_card {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Idle TTL").color(Palette::TEXT_MUTED).size(11.0));
                let mut ttl = app.config.server.idle_ttl_secs;
                if segmented_control(
                    ui,
                    &mut ttl,
                    &[(0, "Off"), (300, "5m"), (1800, "30m"), (3600, "1h")],
                ) {
                    app.config.server.idle_ttl_secs = ttl;
                    app.save_config();
                }
            });
        }

        ui.add_space(6.0);

        // Optional Bearer API Key
        ui.horizontal(|ui| {
            ui.label(RichText::new("API Key").color(Palette::TEXT_MUTED).size(11.5));
            let key_buf = app.config.server.api_key.get_or_insert_with(String::new);
            let te = egui::TextEdit::singleline(key_buf)
                .password(!app.show_api_key)
                .hint_text("Optional Bearer key (off when empty)")
                .desired_width((ui.available_width() - 62.0).max(120.0));
            if ui.add(te).changed() {
                app.save_config();
            }
            if subtle_button(ui, if app.show_api_key { "Hide" } else { "Show" }).clicked() {
                app.show_api_key = !app.show_api_key;
            }
        });

        ui.add_space(8.0);

        // Client Snippet selector + Copy button
        ui.horizontal(|ui| {
            segmented_control(
                ui,
                &mut app.snippet_lang,
                &[
                    (SnippetLang::Curl, "curl"),
                    (SnippetLang::Python, "Python"),
                    (SnippetLang::JavaScript, "JS / TS"),
                ],
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let snippet = build_client_snippet(app);
                if primary_button(ui, "Copy", vec2(54.0, 22.0)).clicked() {
                    ui.ctx().copy_text(snippet);
                    app.push_toast("Copied API snippet to clipboard", false);
                }
            });
        });

        ui.add_space(4.0);
        let snippet = build_client_snippet(app);
        egui::Frame::NONE
            .fill(Palette::BG_INPUT)
            .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(7))
            .inner_margin(Margin::symmetric(10, 7))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ScrollArea::horizontal()
                    .id_salt("snippet_scroll")
                    .max_height(68.0)
                    .show(ui, |ui| {
                        ui.label(mono(snippet, 11.0, Palette::TEXT_SECONDARY));
                    });
            });
    });
}

fn draw_request_inspector(app: &mut EnifApp, ui: &mut Ui) {
    let avail_h = ui.available_height().max(210.0);
    section_card(ui, Some(avail_h), |ui| {
        ui.horizontal(|ui| {
            ui.label(semibold("Live Request Inspector", 14.0, Palette::TEXT_PRIMARY));
            badge(
                ui,
                &format!("{} logged", app.request_logs.len()),
                Palette::TEXT_SECONDARY,
                Palette::BG_ELEVATED,
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if subtle_button(ui, "Clear").clicked() {
                    app.selected_log_id = None;
                    app.send(BackendCommand::ClearRequestLogs);
                }
                ui.add(
                    egui::TextEdit::singleline(&mut app.log_filter)
                        .hint_text("Filter by model or endpoint…")
                        .desired_width(220.0),
                );
            });
        });

        ui.add_space(8.0);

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
        let show_detail = selected.is_some() && body_w >= 920.0;
        let table_w = if show_detail {
            (body_w - 10.0) * 0.63
        } else {
            body_w
        };
        let detail_w = (body_w - 10.0 - table_w).max(250.0);
        let list_h = (avail_h - 68.0).max(140.0);

        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;

            // Left: Request table
            ui.allocate_ui_with_layout(
                vec2(table_w, list_h),
                Layout::top_down(Align::Min),
                |ui| {
                    egui::Frame::NONE
                        .fill(Palette::BG_ELEVATED)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(10, 5))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.add_sized(
                                    vec2(62.0, 14.0),
                                    egui::Label::new(semibold("TIME", 10.0, Palette::TEXT_MUTED)),
                                );
                                ui.add_sized(
                                    vec2(48.0, 14.0),
                                    egui::Label::new(semibold("STATUS", 10.0, Palette::TEXT_MUTED)),
                                );
                                ui.add_sized(
                                    vec2(146.0, 14.0),
                                    egui::Label::new(semibold("ENDPOINT", 10.0, Palette::TEXT_MUTED)),
                                );
                                ui.add_sized(
                                    vec2(148.0, 14.0),
                                    egui::Label::new(semibold("MODEL", 10.0, Palette::TEXT_MUTED)),
                                );
                                ui.add_sized(
                                    vec2(60.0, 14.0),
                                    egui::Label::new(semibold("TTFT", 10.0, Palette::TEXT_MUTED)),
                                );
                                ui.add_sized(
                                    vec2(78.0, 14.0),
                                    egui::Label::new(semibold("SPEED", 10.0, Palette::TEXT_MUTED)),
                                );
                                ui.label(semibold("TOKENS", 10.0, Palette::TEXT_MUTED));
                            });
                        });

                    ui.add_space(4.0);

                    ScrollArea::vertical()
                        .id_salt("req_log_table_scroll")
                        .max_height((list_h - 32.0).max(100.0))
                        .show(ui, |ui| {
                            if filtered.is_empty() {
                                ui.add_space(28.0);
                                ui.vertical_centered(|ui| {
                                    ui.label(semibold(
                                        "Listening for incoming OpenAI-compatible API traffic",
                                        13.0,
                                        Palette::TEXT_SECONDARY,
                                    ));
                                    ui.add_space(4.0);
                                    ui.label(mono(
                                        format!(
                                            "POST {}/chat/completions  ·  POST {}/embeddings  ·  POST {}/messages",
                                            app.active_endpoint_v1(),
                                            app.active_endpoint_v1(),
                                            app.active_endpoint_v1()
                                        ),
                                        11.0,
                                        Palette::TEXT_MUTED,
                                    ));
                                });
                            } else {
                                for entry in &filtered {
                                    let is_selected =
                                        selected.as_ref().is_some_and(|s| s.id == entry.id);
                                    let row_bg = if is_selected {
                                        Palette::ACCENT_DIM.linear_multiply(0.6)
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
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(Margin::symmetric(10, 6))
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
                                                    Palette::GREEN_BRIGHT
                                                } else if entry.status < 500 {
                                                    Palette::AMBER
                                                } else {
                                                    Palette::RED
                                                };
                                                ui.add_sized(
                                                    vec2(48.0, 16.0),
                                                    egui::Label::new(mono(
                                                        format!("● {}", entry.status),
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
                                                    vec2(148.0, 16.0),
                                                    egui::Label::new(mono(
                                                        truncate_str(&entry.model, 20),
                                                        11.5,
                                                        Palette::ACCENT,
                                                    )),
                                                );

                                                let ttft = entry
                                                    .ttft_ms
                                                    .map(|ms| format!("{ms}ms"))
                                                    .unwrap_or_else(|| "—".into());
                                                ui.add_sized(
                                                    vec2(60.0, 16.0),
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
                                                    vec2(78.0, 16.0),
                                                    egui::Label::new(mono(
                                                        tps,
                                                        11.5,
                                                        Palette::GREEN_BRIGHT,
                                                    )),
                                                );

                                                let toks = match (
                                                    entry.prompt_tokens,
                                                    entry.completion_tokens,
                                                ) {
                                                    (Some(p), Some(c)) => format!("{p} → {c}"),
                                                    (None, Some(c)) => format!("{c}"),
                                                    _ => format!("{}ms", entry.duration_ms),
                                                };
                                                ui.label(mono(toks, 11.5, Palette::TEXT_SECONDARY));
                                            });
                                        })
                                        .response
                                        .interact(Sense::click());

                                    if resp.clicked() {
                                        app.selected_log_id = Some(entry.id);
                                    }
                                    ui.add_space(4.0);
                                }
                            }
                        });
                },
            );

            // Right: Selected Request Detail & Latency Breakdown Drawer
            if show_detail && let Some(entry) = selected {
                ui.allocate_ui_with_layout(
                    vec2(detail_w, list_h),
                    Layout::top_down(Align::Min),
                    |ui| {
                        subcard_frame().show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.set_min_height((list_h - 18.0).max(110.0));

                            ui.horizontal(|ui| {
                                ui.label(semibold("Request Inspector", 12.5, Palette::TEXT_PRIMARY));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if entry.streaming {
                                        badge(ui, "SSE STREAM", Palette::ACCENT, Palette::ACCENT_DIM);
                                    }
                                    ui.label(mono(
                                        format!("{}ms", entry.duration_ms),
                                        11.0,
                                        Palette::TEXT_SECONDARY,
                                    ));
                                });
                            });

                            // Visual Prefill (TTFT) vs Decode latency bar
                            if let Some(ttft) = entry.ttft_ms
                                && entry.duration_ms > 0
                            {
                                ui.add_space(4.0);
                                let decode = entry.duration_ms.saturating_sub(ttft);
                                segmented_memory_bar(
                                    ui,
                                    &[
                                        (ttft, Palette::AMBER, "TTFT"),
                                        (decode, Palette::GREEN, "Decode"),
                                    ],
                                    entry.duration_ms,
                                    6.0,
                                );
                                ui.label(mono(
                                    format!("Prefill {ttft}ms · Decode {decode}ms"),
                                    10.0,
                                    Palette::TEXT_MUTED,
                                ));
                            }

                            ui.add_space(4.0);
                            ui.separator();

                            ScrollArea::vertical()
                                .id_salt("req_detail_scroll")
                                .max_height((list_h - 86.0).max(80.0))
                                .show(ui, |ui| {
                                    ui.label(semibold("PROMPT", 10.0, Palette::TEXT_MUTED));
                                    ui.label(mono(
                                        if entry.request_preview.is_empty() {
                                            "(empty)"
                                        } else {
                                            &entry.request_preview
                                        },
                                        11.0,
                                        Palette::TEXT_PRIMARY,
                                    ));

                                    ui.add_space(8.0);
                                    ui.label(semibold("RESPONSE", 10.0, Palette::TEXT_MUTED));
                                    ui.label(mono(
                                        if entry.response_preview.is_empty() {
                                            "(no text output)"
                                        } else {
                                            &entry.response_preview
                                        },
                                        11.0,
                                        Palette::TEXT_SECONDARY,
                                    ));

                                    if let Some(err) = &entry.error {
                                        ui.add_space(8.0);
                                        ui.label(semibold("ERROR", 10.0, Palette::RED));
                                        ui.label(mono(err, 11.0, Palette::RED));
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
        SnippetLang::JavaScript => {
            let auth_hdr = key
                .map(|k| format!(",\n    \"Authorization\": \"Bearer {k}\""))
                .unwrap_or_default();
            format!(
                "const res = await fetch(\"{endpoint}/chat/completions\", {{\n  method: \"POST\",\n  headers: {{ \"Content-Type\": \"application/json\"{auth_hdr} }},\n  body: JSON.stringify({{ model: \"{model}\", messages: [{{ role: \"user\", content: \"Hello\" }}] }})\n}});"
            )
        }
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
