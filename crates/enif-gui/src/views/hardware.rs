use eframe::egui::{self, Align, Layout, ProgressBar, RichText, ScrollArea, Ui, vec2};
use enif_core::{
    BackendPreference, KvCacheQuant, LoadPreset, RopeScaling, SplitMode, estimate_vram_fit,
    format_bytes,
};

use crate::app::EnifApp;
use crate::theme::{Palette, badge, fit_badge, mono, semibold, subcard_frame};
use crate::widgets::{
    pill_toggle, primary_button, section_card, segmented_control, segmented_memory_bar,
    subtle_button,
};

pub fn draw(app: &mut EnifApp, ui: &mut Ui) {
    ScrollArea::vertical()
        .id_salt("hardware_page_scroll")
        .show(ui, |ui| {
            let total_w = ui.available_width();
            let gap = 10.0;
            let left_w = ((total_w - gap) * 0.52).max(320.0);
            let right_w = (total_w - gap - left_w).max(300.0);
            let row_h = 274.0;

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

            // Row 2: Model Load Preset Studio with live Stacked VRAM Budget Bar
            draw_preset_editor(app, ui);
        });
}

fn draw_hardware_card(app: &EnifApp, ui: &mut Ui, height: f32) {
    section_card(ui, Some(height), |ui| {
        ui.horizontal(|ui| {
            ui.label(semibold("Detected Hardware", 14.0, Palette::TEXT_PRIMARY));
            badge(
                ui,
                &format!("{}/{}", app.hardware.os, app.hardware.arch),
                Palette::TEXT_SECONDARY,
                Palette::BG_ELEVATED,
            );
            badge(
                ui,
                &format!(
                    "Recommended: {}",
                    app.hardware.recommended_backend.short_name().to_uppercase()
                ),
                Palette::ACCENT,
                Palette::ACCENT_DIM,
            );
        });

        ui.add_space(8.0);

        if app.hardware.gpus.is_empty() {
            subcard_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(semibold(
                    "No GPU detected — CPU inference fallback",
                    12.5,
                    Palette::AMBER,
                ));
            });
        } else {
            for gpu in &app.hardware.gpus {
                subcard_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(semibold(&gpu.name, 13.0, Palette::TEXT_PRIMARY));
                        badge(ui, gpu.vendor.label(), Palette::ACCENT, Palette::ACCENT_DIM);
                        if gpu.is_integrated {
                            badge(ui, "iGPU", Palette::TEXT_SECONDARY, Palette::BG_INPUT);
                        } else if gpu.is_unified_memory {
                            badge(ui, "UNIFIED", Palette::PURPLE, Palette::PURPLE_BG);
                        } else {
                            badge(ui, "DISCRETE", Palette::GREEN_BRIGHT, Palette::GREEN_BG);
                        }
                    });
                    ui.add_space(5.0);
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
                    ui.add_space(3.0);
                    ui.label(mono(
                        format!(
                            "VRAM: {} used / {} total ({} free)",
                            format_bytes(gpu.vram_used_bytes),
                            format_bytes(gpu.vram_total_bytes),
                            format_bytes(gpu.vram_free_bytes)
                        ),
                        11.0,
                        Palette::TEXT_SECONDARY,
                    ));
                });
                ui.add_space(6.0);
            }
        }

        subcard_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(semibold(&app.hardware.cpu_brand, 12.5, Palette::TEXT_PRIMARY));
            ui.add_space(2.0);
            ui.label(mono(
                format!(
                    "{}P / {}L cores · CPU {:.0}% · RAM {} / {}",
                    app.hardware.cpu_physical_cores,
                    app.hardware.cpu_logical_cores,
                    app.hardware.cpu_usage_percent,
                    format_bytes(app.hardware.ram_used_bytes),
                    format_bytes(app.hardware.ram_total_bytes)
                ),
                11.0,
                Palette::TEXT_SECONDARY,
            ));
        });
    });
}

fn draw_runtime_card(app: &mut EnifApp, ui: &mut Ui, height: f32) {
    section_card(ui, Some(height), |ui| {
        ui.horizontal(|ui| {
            ui.label(semibold("Inference Runtime (llama.cpp)", 14.0, Palette::TEXT_PRIMARY));
            if app.runtime_binary.is_some() {
                badge(ui, "READY", Palette::GREEN_BRIGHT, Palette::GREEN_BG);
            } else {
                badge(ui, "NOT INSTALLED", Palette::AMBER, Palette::AMBER_BG);
            }
        });

        ui.add_space(8.0);

        ui.label(RichText::new("Accelerator Backend").color(Palette::TEXT_MUTED).size(11.5));
        ui.add_space(3.0);
        if segmented_control(
            ui,
            &mut app.config.backend_preference,
            &[
                (BackendPreference::Auto, "Auto"),
                (BackendPreference::Cuda, "CUDA"),
                (BackendPreference::Vulkan, "Vulkan"),
                (BackendPreference::Rocm, "ROCm"),
                (BackendPreference::Metal, "Metal"),
                (BackendPreference::Cpu, "CPU"),
            ],
        ) {
            app.save_config();
        }

        ui.add_space(8.0);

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
                ui.add_space(3.0);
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
                ui.add_space(2.0);
                ui.label(
                    RichText::new("One click fetches the official prebuilt llama.cpp binary for your OS and GPU — zero local CUDA/ROCm compilation needed.")
                        .color(Palette::TEXT_SECONDARY)
                        .size(11.5),
                );
            }
        });

        ui.add_space(10.0);

        if let Some((done, total, msg)) = &app.runtime_install_progress {
            let pct = if *total > 0 {
                (*done as f32 / *total as f32).clamp(0.0, 1.0)
            } else {
                0.08
            };
            ui.label(RichText::new(msg).color(Palette::ACCENT).size(12.0));
            ui.add_space(3.0);
            ui.add(ProgressBar::new(pct).desired_height(7.0).fill(Palette::ACCENT));
        } else {
            ui.horizontal(|ui| {
                let resolved = app.hardware.resolve_backend(app.config.backend_preference);
                if primary_button(
                    ui,
                    &format!("Install / Update ({})", resolved.short_name().to_uppercase()),
                    vec2(170.0, 28.0),
                )
                .clicked()
                {
                    app.start_auto_install_runtime();
                }

                if subtle_button(ui, "Pick Custom Binary…").clicked()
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
    section_card(ui, None, |ui| {
        ui.horizontal(|ui| {
            ui.label(semibold("Model Load Preset Studio", 14.0, Palette::TEXT_PRIMARY));

            let selected_label = app
                .selected_preset_target
                .as_deref()
                .unwrap_or("Global Default Preset");

            egui::ComboBox::from_id_salt("preset_target_combo")
                .width(300.0)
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
                if primary_button(ui, "Save Preset", vec2(96.0, 27.0)).clicked() {
                    app.save_config();
                    app.push_toast("Saved load preset to config.toml", false);
                }
                if subtle_button(ui, "Reset to Defaults").clicked() {
                    if let Some(id) = &app.selected_preset_target {
                        app.config.model_presets.remove(id);
                    } else {
                        app.config.default_preset = LoadPreset::default();
                    }
                    app.save_config();
                }
            });
        });

        ui.add_space(12.0);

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
            .spacing(vec2(20.0, 11.0))
            .show(ui, |ui| {
                // Row 1: GPU Offload Layers + Context Length
                ui.label(RichText::new("GPU Offload Layers").color(Palette::TEXT_SECONDARY));
                ui.horizontal(|ui| {
                    let mut auto_all = preset.gpu_layers.is_none();
                    if pill_toggle(ui, &mut auto_all, "All").changed() {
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
                    segmented_control(
                        ui,
                        &mut preset.context_length,
                        &[
                            (4096, "4K"),
                            (8192, "8K"),
                            (16384, "16K"),
                            (32768, "32K"),
                        ],
                    );
                    ui.add(
                        egui::DragValue::new(&mut preset.context_length)
                            .range(512..=262_144)
                            .speed(256),
                    );
                });
                ui.end_row();

                // Row 2: Flash Attention + KV Cache Quantization
                ui.label(RichText::new("Flash Attention").color(Palette::TEXT_SECONDARY));
                pill_toggle(ui, &mut preset.flash_attention, "Enable Flash Attention (-fa)");

                ui.label(RichText::new("KV Cache Quant (K / V)").color(Palette::TEXT_SECONDARY));
                ui.horizontal(|ui| {
                    segmented_control(
                        ui,
                        &mut preset.kv_cache_k,
                        &[
                            (KvCacheQuant::F16, "f16"),
                            (KvCacheQuant::Q8_0, "q8_0"),
                            (KvCacheQuant::Q4_0, "q4_0"),
                        ],
                    );
                    ui.label(RichText::new("/").color(Palette::TEXT_MUTED));
                    segmented_control(
                        ui,
                        &mut preset.kv_cache_v,
                        &[
                            (KvCacheQuant::F16, "f16"),
                            (KvCacheQuant::Q8_0, "q8_0"),
                            (KvCacheQuant::Q4_0, "q4_0"),
                        ],
                    );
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
                    if pill_toggle(ui, &mut auto_threads, "Auto").changed() {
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
                ui.label(RichText::new("Memory & Mode").color(Palette::TEXT_SECONDARY));
                ui.horizontal(|ui| {
                    pill_toggle(ui, &mut preset.mmap, "mmap");
                    pill_toggle(ui, &mut preset.mlock, "mlock");
                    pill_toggle(ui, &mut preset.embeddings, "Embeddings");
                });

                ui.label(RichText::new("RoPE Scaling").color(Palette::TEXT_SECONDARY));
                segmented_control(
                    ui,
                    &mut preset.rope_scaling,
                    &[
                        (RopeScaling::None, "Model Default"),
                        (RopeScaling::Linear, "Linear"),
                        (RopeScaling::Yarn, "YaRN"),
                    ],
                );
                ui.end_row();

                // Row 5: Multi-GPU Split + Parallel Slots
                ui.label(RichText::new("Multi-GPU Split").color(Palette::TEXT_SECONDARY));
                ui.horizontal(|ui| {
                    segmented_control(
                        ui,
                        &mut preset.split_mode,
                        &[
                            (SplitMode::Layer, "Layer"),
                            (SplitMode::Row, "Row"),
                            (SplitMode::None, "Single"),
                        ],
                    );
                    let ts = preset.tensor_split.get_or_insert_with(String::new);
                    ui.add(
                        egui::TextEdit::singleline(ts)
                            .hint_text("50,50")
                            .desired_width(72.0),
                    );
                });

                ui.label(RichText::new("Parallel Request Slots").color(Palette::TEXT_SECONDARY));
                ui.add(egui::DragValue::new(&mut preset.parallel_slots).range(1..=16));
                ui.end_row();
            });

        // Stacked Memory Budget Visualization (Weights + KV Cache + Runtime vs GPU VRAM!)
        if let Some(model) = target_model {
            let total_vram = app.hardware.total_vram_bytes();
            let est = estimate_vram_fit(
                model.total_bytes,
                model.metadata.as_ref(),
                preset,
                total_vram,
                app.hardware.ram_total_bytes,
            );
            ui.add_space(12.0);
            subcard_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(semibold("VRAM Footprint Breakdown", 12.0, Palette::TEXT_PRIMARY));
                    fit_badge(ui, est.fit);
                    ui.label(mono(
                        format!(
                            "Weights {}  +  KV Cache {}  +  Runtime {}  =  Total {}  (GPU {})",
                            format_bytes(est.weights_bytes),
                            format_bytes(est.kv_cache_bytes),
                            format_bytes(est.compute_overhead_bytes),
                            format_bytes(est.total_required_bytes),
                            format_bytes(total_vram)
                        ),
                        11.0,
                        Palette::TEXT_SECONDARY,
                    ));
                });
                if total_vram > 0 {
                    ui.add_space(6.0);
                    segmented_memory_bar(
                        ui,
                        &[
                            (est.weights_bytes, Palette::GREEN, "Weights"),
                            (est.kv_cache_bytes, Palette::ACCENT, "KV Cache"),
                            (est.compute_overhead_bytes, Palette::PURPLE, "Compute"),
                        ],
                        total_vram.max(est.total_required_bytes),
                        8.0,
                    );
                }
            });
        }
    });
}
