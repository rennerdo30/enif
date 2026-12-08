use eframe::egui::{self, Align, Button, Color32, Layout, ProgressBar, RichText, ScrollArea, Ui, vec2};
use enif_core::{
    BackendPreference, KvCacheQuant, LoadPreset, RopeScaling, SplitMode, estimate_vram_fit,
    format_bytes,
};

use crate::app::EnifApp;
use crate::backend::BackendCommand;
use crate::theme::{Palette, badge, card_frame, fit_badge, mono, semibold, subcard_frame};

pub fn draw(app: &mut EnifApp, ui: &mut Ui) {
    ScrollArea::vertical()
        .id_salt("hardware_page_scroll")
        .show(ui, |ui| {
            let total_w = ui.available_width();
            let gap = 10.0;
            let left_w = ((total_w - gap) * 0.52).max(320.0);
            let right_w = (total_w - gap - left_w).max(300.0);

            let row_h = 264.0;
            // Row 1: Detected Hardware (left) + llama.cpp Runtime Manager (right)
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = gap;

                ui.allocate_ui_with_layout(
                    vec2(left_w, row_h),
                    Layout::top_down(Align::Min),
                    |ui| {
                        draw_hardware_card(app, ui, row_h);
                    },
                );

                ui.allocate_ui_with_layout(
                    vec2(right_w, row_h),
                    Layout::top_down(Align::Min),
                    |ui| {
                        draw_runtime_card(app, ui, row_h);
                    },
                );
            });

            ui.add_space(10.0);

            // Row 2: Per-Model & Default Load Preset Editor
            draw_preset_editor(app, ui);
        });
}

fn draw_hardware_card(app: &EnifApp, ui: &mut Ui, height: f32) {
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.set_min_height(height - 24.0);

        ui.horizontal(|ui| {
            ui.label(semibold("Detected Hardware", 14.5, Palette::TEXT_PRIMARY));
            badge(
                ui,
                &format!("{}/{}", app.hardware.os, app.hardware.arch),
                Palette::TEXT_SECONDARY,
                Palette::BG_ELEVATED,
            );
            badge(
                ui,
                &format!("Recommended: {}", app.hardware.recommended_backend.short_name().to_uppercase()),
                Palette::ACCENT,
                Palette::ACCENT_DIM,
            );
        });

        ui.add_space(8.0);

        // GPUs
        if app.hardware.gpus.is_empty() {
            subcard_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(semibold("No GPU detected — CPU inference fallback", 12.5, Palette::AMBER));
            });
        } else {
            for gpu in &app.hardware.gpus {
                subcard_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(semibold(&gpu.name, 13.0, Palette::TEXT_PRIMARY));
                        badge(
                            ui,
                            gpu.vendor.label(),
                            Palette::ACCENT,
                            Palette::ACCENT_DIM,
                        );
                        if gpu.is_integrated {
                            badge(ui, "iGPU", Palette::TEXT_SECONDARY, Palette::BG_INPUT);
                        } else if gpu.is_unified_memory {
                            badge(ui, "UNIFIED", Palette::PURPLE, Palette::PURPLE_BG);
                        } else {
                            badge(ui, "DISCRETE", Palette::GREEN, Palette::GREEN_BG);
                        }
                    });
                    ui.add_space(4.0);
                    let ratio = if gpu.vram_total_bytes > 0 {
                        (gpu.vram_used_bytes as f32 / gpu.vram_total_bytes as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    ui.add(
                        ProgressBar::new(ratio)
                            .desired_height(6.0)
                            .fill(if ratio > 0.85 {
                                Palette::AMBER
                            } else {
                                Palette::GREEN
                            }),
                    );
                    ui.add_space(2.0);
                    ui.label(mono(
                        format!(
                            "VRAM: {} used / {} total ({} free)",
                            format_bytes(gpu.vram_used_bytes),
                            format_bytes(gpu.vram_total_bytes),
                            format_bytes(gpu.vram_free_bytes)
                        ),
                        11.5,
                        Palette::TEXT_SECONDARY,
                    ));
                });
                ui.add_space(5.0);
            }
        }

        // CPU & System RAM
        subcard_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(semibold(&app.hardware.cpu_brand, 12.5, Palette::TEXT_PRIMARY));
            ui.label(mono(
                format!(
                    "{} physical / {} logical cores · CPU {:.0}% · RAM {} used / {} total",
                    app.hardware.cpu_physical_cores,
                    app.hardware.cpu_logical_cores,
                    app.hardware.cpu_usage_percent,
                    format_bytes(app.hardware.ram_used_bytes),
                    format_bytes(app.hardware.ram_total_bytes)
                ),
                11.5,
                Palette::TEXT_SECONDARY,
            ));
        });
    });
}

fn draw_runtime_card(app: &mut EnifApp, ui: &mut Ui, height: f32) {
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.set_min_height(height - 24.0);

        ui.horizontal(|ui| {
            ui.label(semibold("Inference Runtime (llama.cpp)", 14.5, Palette::TEXT_PRIMARY));
            if app.runtime_binary.is_some() {
                badge(ui, "READY", Palette::GREEN, Palette::GREEN_BG);
            } else {
                badge(ui, "NOT INSTALLED", Palette::AMBER, Palette::AMBER_BG);
            }
        });

        ui.add_space(8.0);

        ui.horizontal(|ui| {
            ui.label(RichText::new("Accelerator Backend").color(Palette::TEXT_SECONDARY));
            egui::ComboBox::from_id_salt("backend_pref_combo")
                .width(210.0)
                .selected_text(app.config.backend_preference.label())
                .show_ui(ui, |ui| {
                    for pref in BackendPreference::ALL {
                        if ui
                            .selectable_value(&mut app.config.backend_preference, pref, pref.label())
                            .changed()
                        {
                            app.save_config();
                        }
                    }
                });
        });

        ui.add_space(6.0);

        subcard_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            if let Some(bin) = &app.runtime_binary {
                ui.horizontal(|ui| {
                    ui.label(semibold("Active binary:", 12.0, Palette::TEXT_SECONDARY));
                    badge(
                        ui,
                        &bin.backend.short_name().to_uppercase(),
                        Palette::ACCENT,
                        Palette::ACCENT_DIM,
                    );
                    if let Some(ver) = &bin.version {
                        badge(ui, ver, Palette::TEXT_SECONDARY, Palette::BG_INPUT);
                    }
                });
                ui.label(mono(
                    bin.path.display().to_string(),
                    11.0,
                    Palette::TEXT_PRIMARY,
                ));
            } else {
                ui.label(semibold(
                    "No llama-server executable found",
                    12.5,
                    Palette::AMBER,
                ));
                ui.label(
                    RichText::new("Click Install below to fetch the official prebuilt llama.cpp binary for your OS and GPU — no local CUDA/ROCm compiler needed.")
                        .color(Palette::TEXT_SECONDARY)
                        .size(11.5),
                );
            }
        });

        ui.add_space(8.0);

        if let Some((done, total, msg)) = &app.runtime_install_progress {
            let pct = if *total > 0 {
                (*done as f32 / *total as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ui.label(RichText::new(msg).color(Palette::ACCENT).size(12.0));
            ui.add(ProgressBar::new(pct).desired_height(7.0).fill(Palette::ACCENT));
        } else {
            ui.horizontal(|ui| {
                let resolved = app.hardware.resolve_backend(app.config.backend_preference);
                if ui
                    .add(
                        Button::new(semibold(
                            format!("Install / Update ({})", resolved.short_name().to_uppercase()),
                            12.5,
                            Color32::WHITE,
                        ))
                        .fill(Color32::from_rgb(2, 132, 199)),
                    )
                    .clicked()
                {
                    app.runtime_install_progress =
                        Some((0, 0, "Contacting GitHub Releases…".to_string()));
                    app.send(BackendCommand::InstallRuntime {
                        backend: resolved,
                        runtime_dir: app.config.runtime_dir.clone(),
                    });
                }

                if ui.button("Pick Custom Binary…").clicked()
                    && let Some(path) = rfd::FileDialog::new().pick_file()
                {
                    app.config.custom_llama_server_path = Some(path);
                    app.save_config();
                    app.push_toast("Updated custom llama-server path", false);
                }
            });
        }
    });
}

fn draw_preset_editor(app: &mut EnifApp, ui: &mut Ui) {
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());

        // Header + target selector (Default vs per-model override)
        ui.horizontal(|ui| {
            ui.label(semibold("Model Load Presets", 14.5, Palette::TEXT_PRIMARY));

            let selected_label = app
                .selected_preset_target
                .as_deref()
                .unwrap_or("Global Default Preset");

            egui::ComboBox::from_id_salt("preset_target_combo")
                .width(290.0)
                .selected_text(selected_label)
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut app.selected_preset_target,
                        None,
                        "Global Default Preset",
                    );
                    for m in &app.local_models {
                        let has_override = app.config.model_presets.contains_key(&m.id);
                        let label = if has_override {
                            format!("{}  (custom)", m.id)
                        } else {
                            m.id.clone()
                        };
                        ui.selectable_value(
                            &mut app.selected_preset_target,
                            Some(m.id.clone()),
                            label,
                        );
                    }
                });

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add(
                        Button::new(semibold("Save Preset", 12.5, Color32::WHITE))
                            .fill(Color32::from_rgb(2, 132, 199)),
                    )
                    .clicked()
                {
                    app.save_config();
                    app.push_toast("Saved load preset to config.toml", false);
                }
                if ui.button("Reset to Defaults").clicked() {
                    if let Some(id) = &app.selected_preset_target {
                        app.config.model_presets.remove(id);
                    } else {
                        app.config.default_preset = LoadPreset::default();
                    }
                    app.save_config();
                }
            });
        });

        ui.add_space(10.0);

        let target_model = app
            .selected_preset_target
            .as_ref()
            .and_then(|id| app.local_models.iter().find(|m| &m.id == id))
            .cloned();

        let preset: &mut LoadPreset = match &app.selected_preset_target {
            Some(id) => {
                let default_copy = app.config.default_preset.clone();
                app.config
                    .model_presets
                    .entry(id.clone())
                    .or_insert(default_copy)
            }
            None => &mut app.config.default_preset,
        };

        let max_layers = target_model
            .as_ref()
            .and_then(|m| m.block_count())
            .unwrap_or(80);

        egui::Grid::new("preset_editor_grid")
            .num_columns(4)
            .spacing(vec2(18.0, 10.0))
            .show(ui, |ui| {
                // Row 1: GPU Offload Layers + Context Length
                ui.label(RichText::new("GPU Offload Layers").color(Palette::TEXT_SECONDARY));
                ui.horizontal(|ui| {
                    let mut auto_all = preset.gpu_layers.is_none();
                    if ui.checkbox(&mut auto_all, "All").changed() {
                        preset.gpu_layers = if auto_all { None } else { Some(max_layers) };
                    }
                    if let Some(ref mut ngl) = preset.gpu_layers {
                        ui.add(egui::Slider::new(ngl, 0..=max_layers));
                    } else {
                        ui.label(mono("Auto (-ngl 999)", 11.5, Palette::ACCENT));
                    }
                });

                ui.label(RichText::new("Context Length (n_ctx)").color(Palette::TEXT_SECONDARY));
                ui.horizontal(|ui| {
                    ui.add(
                        egui::DragValue::new(&mut preset.context_length)
                            .range(512..=262_144)
                            .speed(256),
                    );
                    for quick in [4096u32, 8192, 16384, 32768] {
                        if ui.small_button(format!("{}K", quick / 1024)).clicked() {
                            preset.context_length = quick;
                        }
                    }
                });
                ui.end_row();

                // Row 2: Flash Attention + KV Cache Quantization
                ui.label(RichText::new("Flash Attention").color(Palette::TEXT_SECONDARY));
                ui.checkbox(&mut preset.flash_attention, "Enable Flash Attention (-fa)");

                ui.label(RichText::new("KV Cache Quant (K / V)").color(Palette::TEXT_SECONDARY));
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("kv_k_combo")
                        .width(74.0)
                        .selected_text(preset.kv_cache_k.cli_value())
                        .show_ui(ui, |ui| {
                            for q in KvCacheQuant::ALL {
                                ui.selectable_value(&mut preset.kv_cache_k, q, q.cli_value());
                            }
                        });
                    ui.label("/");
                    egui::ComboBox::from_id_salt("kv_v_combo")
                        .width(74.0)
                        .selected_text(preset.kv_cache_v.cli_value())
                        .show_ui(ui, |ui| {
                            for q in KvCacheQuant::ALL {
                                ui.selectable_value(&mut preset.kv_cache_v, q, q.cli_value());
                            }
                        });
                });
                ui.end_row();

                // Row 3: Batch / uBatch + CPU Threads
                ui.label(RichText::new("Batch / uBatch Size").color(Palette::TEXT_SECONDARY));
                ui.horizontal(|ui| {
                    ui.add(
                        egui::DragValue::new(&mut preset.batch_size)
                            .range(64..=16384)
                            .speed(64)
                            .prefix("b="),
                    );
                    ui.add(
                        egui::DragValue::new(&mut preset.ubatch_size)
                            .range(32..=8192)
                            .speed(32)
                            .prefix("ub="),
                    );
                });

                ui.label(RichText::new("CPU Threads").color(Palette::TEXT_SECONDARY));
                ui.horizontal(|ui| {
                    let mut auto_threads = preset.threads.is_none();
                    if ui.checkbox(&mut auto_threads, "Auto").changed() {
                        preset.threads = if auto_threads {
                            None
                        } else {
                            Some(app.hardware.cpu_physical_cores.max(1) as u32)
                        };
                    }
                    if let Some(ref mut t) = preset.threads {
                        ui.add(egui::DragValue::new(t).range(1..=256));
                    }
                });
                ui.end_row();

                // Row 4: Memory flags + RoPE Scaling
                ui.label(RichText::new("Memory Mapping").color(Palette::TEXT_SECONDARY));
                ui.horizontal(|ui| {
                    ui.checkbox(&mut preset.mmap, "mmap");
                    ui.checkbox(&mut preset.mlock, "mlock");
                    ui.checkbox(&mut preset.embeddings, "Embeddings");
                });

                ui.label(RichText::new("RoPE Scaling").color(Palette::TEXT_SECONDARY));
                egui::ComboBox::from_id_salt("rope_scaling_combo")
                    .width(150.0)
                    .selected_text(preset.rope_scaling.label())
                    .show_ui(ui, |ui| {
                        for r in RopeScaling::ALL {
                            ui.selectable_value(&mut preset.rope_scaling, r, r.label());
                        }
                    });
                ui.end_row();

                // Row 5: Multi-GPU Split + Parallel Slots
                ui.label(RichText::new("Multi-GPU Split").color(Palette::TEXT_SECONDARY));
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("split_mode_combo")
                        .width(110.0)
                        .selected_text(preset.split_mode.label())
                        .show_ui(ui, |ui| {
                            for s in SplitMode::ALL {
                                ui.selectable_value(&mut preset.split_mode, s, s.label());
                            }
                        });
                    let ts = preset.tensor_split.get_or_insert_with(String::new);
                    ui.add(
                        egui::TextEdit::singleline(ts)
                            .hint_text("e.g. 50,50")
                            .desired_width(92.0),
                    );
                });

                ui.label(RichText::new("Parallel Request Slots").color(Palette::TEXT_SECONDARY));
                ui.add(egui::DragValue::new(&mut preset.parallel_slots).range(1..=16));
                ui.end_row();
            });

        // Live VRAM footprint preview when inspecting a specific local model
        if let Some(model) = target_model {
            let est = estimate_vram_fit(
                model.total_bytes,
                model.metadata.as_ref(),
                preset,
                app.hardware.total_vram_bytes(),
                app.hardware.ram_total_bytes,
            );
            ui.add_space(10.0);
            subcard_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(semibold("Estimated Footprint:", 12.0, Palette::TEXT_PRIMARY));
                    fit_badge(ui, est.fit);
                    ui.label(mono(
                        format!(
                            "Weights {} + KV Cache {} + Runtime {} = Total {}",
                            format_bytes(est.weights_bytes),
                            format_bytes(est.kv_cache_bytes),
                            format_bytes(est.compute_overhead_bytes),
                            format_bytes(est.total_required_bytes)
                        ),
                        11.5,
                        Palette::TEXT_SECONDARY,
                    ));
                });
            });
        }
    });
}
