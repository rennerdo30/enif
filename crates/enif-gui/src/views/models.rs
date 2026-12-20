//! Models: local library, model hub discovery and the download queue.

use eframe::egui::{
    Align, Align2, CornerRadius, Layout, Rect, ScrollArea, Sense, Stroke, StrokeKind, Ui, pos2,
    vec2,
};
use enif_core::{ModelEngine, VramFitLevel, estimate_model_vram, format_bytes, format_params};
use enif_hf::{DownloadStatus, HfGgufOption};

use super::{fit_color, format_count, format_eta, model_org, short_model_name, slot_index};
use crate::app::{EnifApp, ModelsSubTab, NavTab};
use crate::backend::BackendCommand;
use crate::theme::{
    alpha, metrics, mono_font, p, regular_font, semibold_font, slot_color, type_scale,
};
use crate::widgets::{
    Btn, FieldOpts, IconKind, PAGE_HEADER_H, button, button_h, button_sm, chip, draw_icon,
    empty_state, icon_button, page_header, paint_progress, paint_text_fit, panel_at, panel_header,
    tab_bar, text_field, vline,
};

const TABS_H: f32 = 36.0;
const LIB_ROW_H: f32 = 66.0;
const REPO_ROW_H: f32 = 58.0;
const QUANT_ROW_H: f32 = 56.0;
const DL_ROW_H: f32 = 84.0;
const MIN_PANEL_H: f32 = 300.0;
const FAMILIES: [&str; 6] = [
    "Qwen2.5-Coder",
    "Llama-3.3",
    "DeepSeek-R1",
    "Gemma-3",
    "Mistral-Small",
    "nomic-embed",
];

pub fn draw(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    let disk: u64 = app.local_models.iter().map(|m| m.total_bytes).sum();
    let dirs = app.config.extra_model_dirs.len();
    let subtitle = format!(
        "{} on disk  ·  {}  ·  {}{}",
        app.local_models.len(),
        format_bytes(disk),
        app.config.models_dir.display(),
        if dirs > 0 {
            format!("  +{dirs} linked")
        } else {
            String::new()
        }
    );
    page_header(ui, "Models", &subtitle, |ui| {
        if button_sm(ui, Btn::Ghost, Some(IconKind::Refresh), "Rescan").clicked() {
            app.send(BackendCommand::RescanModels(app.config.clone()));
        }
        if button_sm(ui, Btn::Ghost, Some(IconKind::Folder), "Add folder").clicked()
            && let Some(dir) = rfd::FileDialog::new().pick_folder()
            && !app.config.all_model_dirs().contains(&dir)
        {
            app.config.extra_model_dirs.push(dir);
            app.save_config();
            app.send(BackendCommand::RescanModels(app.config.clone()));
            app.push_toast("Added model folder and rescanned", false);
        }
        if button_sm(ui, Btn::Secondary, Some(IconKind::FilePlus), "Import GGUF").clicked()
            && let Some(file) = rfd::FileDialog::new()
                .add_filter("GGUF model", &["gguf"])
                .pick_file()
        {
            app.send(BackendCommand::ImportModel {
                source: file,
                copy: false,
            });
        }
    });
    ui.add_space(8.0);

    let active = app.active_download_count();
    let tabs = [
        (
            ModelsSubTab::Local,
            "Library",
            Some((app.local_models.len().to_string(), pal.text_2)),
        ),
        (ModelsSubTab::Discover, "Discover", None),
        (
            ModelsSubTab::Downloads,
            "Downloads",
            if active > 0 {
                Some((format!("{active} active"), pal.accent))
            } else {
                (!app.downloads.is_empty()).then(|| (app.downloads.len().to_string(), pal.text_2))
            },
        ),
    ];
    tab_bar(ui, "models_tabs", &mut app.models_subtab, &tabs);
    ui.add_space(metrics::GAP + 2.0);

    let used = PAGE_HEADER_H + 8.0 + TABS_H + metrics::GAP + 2.0 + app.banner_height();
    let avail_h = (app.canvas_size.y - used).max(MIN_PANEL_H);
    match app.models_subtab {
        ModelsSubTab::Local => draw_library(app, ui, avail_h),
        ModelsSubTab::Discover => draw_discover(app, ui, avail_h),
        ModelsSubTab::Downloads => draw_downloads(app, ui, avail_h),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Library
// ─────────────────────────────────────────────────────────────────────────────

fn draw_library(app: &mut EnifApp, ui: &mut Ui, h: f32) {
    let rect = Rect::from_min_size(ui.cursor().min, vec2(ui.available_width(), h));
    panel_at(ui, rect, |ui| {
        let pal = p();
        let filter_w = 280.0;
        panel_header(
            ui,
            "Installed models",
            Some("Local models Enif can serve"),
            |ui| {
                text_field(
                    ui,
                    &mut app.local_model_filter,
                    "Filter by name, quant or architecture",
                    filter_w,
                    FieldOpts {
                        icon: Some(IconKind::Search),
                        height: Some(metrics::CONTROL_H_SM + 2.0),
                        ..Default::default()
                    },
                );
            },
        );
        ui.add_space(12.0);

        let filter = app.local_model_filter.trim().to_ascii_lowercase();
        let models: Vec<_> = app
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

        if models.is_empty() {
            ui.add_space(60.0);
            empty_state(
                ui,
                IconKind::Models,
                if app.local_models.is_empty() {
                    "No local models yet"
                } else {
                    "No models match the filter"
                },
                "Discover quantized GGUF models or link an existing folder — no lock-in.",
            );
            ui.add_space(14.0);
            ui.vertical_centered(|ui| {
                if button(ui, Btn::Primary, Some(IconKind::Search), "Discover models").clicked() {
                    app.models_subtab = ModelsSubTab::Discover;
                }
            });
            return;
        }

        // Column layout: model (flex) | size | VRAM fit | actions.
        let w = ui.available_width();
        let size_w = 96.0;
        let fit_w = (w * 0.26).clamp(200.0, 280.0);
        let act_w = 190.0;
        let name_w = w - size_w - fit_w - act_w;
        let head = ui.allocate_exact_size(vec2(w, 22.0), Sense::hover()).0;
        let painter = ui.painter().clone();
        let cols = [
            ("MODEL", head.left(), Align2::LEFT_CENTER),
            (
                "ON DISK",
                head.left() + name_w + size_w - 12.0,
                Align2::RIGHT_CENTER,
            ),
            (
                "GPU FIT",
                head.left() + name_w + size_w + 16.0,
                Align2::LEFT_CENTER,
            ),
        ];
        for (t, x, a) in cols {
            painter.text(
                pos2(x, head.center().y),
                a,
                t,
                semibold_font(type_scale::OVERLINE),
                pal.text_3,
            );
        }
        painter.line_segment(
            [head.left_bottom(), head.right_bottom()],
            Stroke::new(1.0, pal.line_soft),
        );

        let total_vram = app.hardware.total_vram_bytes();
        let total_ram = app.hardware.ram_total_bytes;
        let mut load_id = None;
        let mut unload_id = None;
        let mut preset_id = None;
        ScrollArea::vertical()
            .id_salt("library_rows")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                for m in &models {
                    let (r, resp) = ui.allocate_exact_size(vec2(w, LIB_ROW_H), Sense::hover());
                    let painter = ui.painter();
                    if resp.hovered() {
                        painter.rect_filled(
                            r.shrink2(vec2(0.0, 2.0)),
                            CornerRadius::same(6),
                            alpha(pal.hover, 0.5),
                        );
                    }
                    painter.line_segment(
                        [
                            r.left_bottom() - vec2(0.0, 0.5),
                            r.right_bottom() - vec2(0.0, 0.5),
                        ],
                        Stroke::new(1.0, pal.line_soft),
                    );
                    let slot = slot_index(app, &m.id);
                    let preset = app.config.preset_for(&m.id);
                    let fit = estimate_model_vram(m, &preset, total_vram, total_ram);

                    // Name + tags.
                    let x0 = r.left() + 4.0;
                    let y1 = r.center().y - 10.0;
                    let mut x = x0;
                    if let Some(i) = slot {
                        painter.rect_filled(
                            Rect::from_center_size(pos2(x + 4.0, y1), vec2(8.0, 8.0)),
                            CornerRadius::same(2),
                            slot_color(i),
                        );
                        x += 16.0;
                    }
                    let nr = paint_text_fit(
                        painter,
                        pos2(x, y1),
                        Align2::LEFT_CENTER,
                        short_model_name(&m.id),
                        semibold_font(type_scale::BODY + 0.5),
                        pal.text,
                        name_w - 170.0 - (x - x0),
                    );
                    let mut tx = nr.right() + 10.0;
                    let mut tags: Vec<(String, _, _)> =
                        vec![(m.quant_display().to_string(), pal.accent, pal.accent_soft)];
                    if m.is_moe() {
                        let moe_lbl = match (m.expert_count(), m.expert_used_count()) {
                            (Some(e), Some(a)) => format!("MOE {e}×{a}"),
                            (Some(e), None) => format!("MOE {e}E"),
                            _ => "MOE".into(),
                        };
                        tags.push((moe_lbl, pal.violet, pal.violet_soft));
                    }
                    if m.is_transcription() {
                        tags.push(("STT".into(), pal.accent, pal.accent_soft));
                    }
                    if m.is_speech() {
                        tags.push(("TTS".into(), pal.accent, pal.accent_soft));
                    }
                    if m.engine == enif_core::ModelEngine::StableDiffusionCpp {
                        tags.push(("IMAGE".into(), pal.violet, pal.violet_soft));
                    }
                    if m.is_embedding() {
                        tags.push(("EMBED".into(), pal.violet, pal.violet_soft));
                    }
                    if m.is_rerank() {
                        tags.push(("RERANK".into(), pal.violet, pal.violet_soft));
                    }
                    if app
                        .config
                        .model_presets
                        .get(&m.id)
                        .is_some_and(|p| p.keep_loaded)
                    {
                        tags.push(("PINNED".into(), pal.green, pal.green_soft));
                    }
                    if m.supports_vision() {
                        tags.push(("VISION".into(), pal.violet, pal.violet_soft));
                    }
                    if slot.is_some() {
                        tags.push(("IN MEMORY".into(), pal.green, pal.green_soft));
                    }
                    for (t, fg, bg) in tags {
                        let g =
                            painter.layout_no_wrap(t, semibold_font(type_scale::CAPTION - 1.0), fg);
                        let tr =
                            Rect::from_min_size(pos2(tx, y1 - 9.0), vec2(g.size().x + 10.0, 18.0));
                        painter.rect_filled(tr, CornerRadius::same(4), bg);
                        painter.galley(
                            pos2(tr.left() + 5.0, tr.center().y - g.size().y / 2.0),
                            g,
                            fg,
                        );
                        tx = tr.right() + 5.0;
                    }
                    let mut meta = match m.engine {
                        ModelEngine::WhisperCpp => {
                            vec!["whisper.cpp".to_string(), "speech-to-text".to_string()]
                        }
                        ModelEngine::Onnx => {
                            // The ONNX and TTS badges and the CPU fit column say the rest.
                            let mut parts = Vec::new();
                            if let Some(onnx) = &m.onnx {
                                parts.push(onnx.family.label().to_string());
                                parts.push(format!("{} voices", onnx.voices.len()));
                                if onnx.accent {
                                    parts.push("accent control".to_string());
                                }
                            }
                            parts
                        }
                        ModelEngine::StableDiffusionCpp => {
                            let mut parts = vec![
                                "stable-diffusion.cpp".to_string(),
                                "image generation".to_string(),
                            ];
                            if let Some(sd) = &m.sd_components {
                                let mut comps = Vec::new();
                                if sd.vae_path.is_some() {
                                    comps.push("VAE");
                                }
                                if sd.clip_l_path.is_some() {
                                    comps.push("CLIP-L");
                                }
                                if sd.clip_g_path.is_some() {
                                    comps.push("CLIP-G");
                                }
                                if sd.t5xxl_path.is_some() {
                                    comps.push("T5-XXL");
                                }
                                if sd.llm_path.is_some() {
                                    comps.push("LLM");
                                }
                                if !comps.is_empty() {
                                    parts.push(comps.join(" + "));
                                }
                            }
                            parts
                        }
                        ModelEngine::Mlx => {
                            vec!["mlx".to_string(), "Apple Silicon".to_string()]
                        }
                        ModelEngine::LlamaCpp => {
                            let params = m
                                .parameter_count()
                                .map(format_params)
                                .unwrap_or_else(|| "—".into());
                            let mut parts =
                                vec![m.architecture().to_string(), format!("{params} params")];
                            if let Some(l) = m.block_count() {
                                parts.push(format!("{l} layers"));
                            }
                            if let Some(c) = m.context_length() {
                                parts.push(format!("{}K ctx", c / 1024));
                            }
                            parts
                        }
                    };
                    if let Some(org) = model_org(&m.id) {
                        meta.push(org.to_string());
                    }
                    paint_text_fit(
                        painter,
                        pos2(x0, r.center().y + 11.0),
                        Align2::LEFT_CENTER,
                        &meta.join("  ·  "),
                        mono_font(type_scale::CAPTION),
                        pal.text_3,
                        name_w - 16.0,
                    );

                    // Size column.
                    let sx = r.left() + name_w + size_w - 12.0;
                    painter.text(
                        pos2(sx, r.center().y),
                        Align2::RIGHT_CENTER,
                        format_bytes(m.total_bytes),
                        mono_font(type_scale::LABEL),
                        pal.text,
                    );

                    // Fit gauge.
                    let gx = r.left() + name_w + size_w + 16.0;
                    let gw = fit_w - 40.0;
                    let active_moe = fit.moe_plan.as_ref().filter(|p| p.action.is_offloading());
                    let display_vram =
                        active_moe.map_or(fit.total_required_bytes, |p| p.estimated_vram_bytes);
                    let fit_lbl = if active_moe.is_some() && fit.fit == VramFitLevel::PartialOffload
                    {
                        "MoE cache"
                    } else {
                        fit_text(fit.fit)
                    };
                    if m.is_cpu_only()
                        || (m.engine == ModelEngine::Onnx && preset.gpu_layers == Some(0))
                    {
                        draw_cpu_fit(ui, pos2(gx, r.center().y), gw);
                    } else {
                        draw_fit_gauge(
                            ui,
                            pos2(gx, r.center().y),
                            gw,
                            display_vram,
                            total_vram,
                            fit.fit,
                            fit_lbl,
                        );
                    }

                    // Actions.
                    let ar = Rect::from_min_max(
                        pos2(r.right() - act_w, r.top()),
                        pos2(r.right() - 4.0, r.bottom()),
                    );
                    let mut child = ui.new_child(
                        eframe::egui::UiBuilder::new()
                            .max_rect(ar)
                            .layout(Layout::right_to_left(Align::Center)),
                    );
                    child.spacing_mut().item_spacing.x = 6.0;
                    child.push_id(&m.id, |ui| {
                        if slot.is_some() {
                            if button_h(
                                ui,
                                Btn::Secondary,
                                Some(IconKind::Eject),
                                "Unload",
                                metrics::CONTROL_H_SM + 2.0,
                                104.0,
                            )
                            .clicked()
                            {
                                unload_id = Some(m.id.clone());
                            }
                        } else {
                            let missing_rt = app.runtime_for(m.engine).is_none();
                            let label = if missing_rt { "Install & load" } else { "Load" };
                            let icon = if missing_rt {
                                IconKind::Download
                            } else {
                                IconKind::Play
                            };
                            if button_h(
                                ui,
                                Btn::Primary,
                                Some(icon),
                                label,
                                metrics::CONTROL_H_SM + 2.0,
                                104.0,
                            )
                            .clicked()
                            {
                                load_id = Some(m.id.clone());
                            }
                        }
                        if icon_button(ui, IconKind::Sliders, "Edit load preset", 28.0).clicked() {
                            preset_id = Some(m.id.clone());
                        }
                    });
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
            app.nav = NavTab::Presets;
        }
    });
}

/// Fit column of a CPU-only model (built-in ONNX engine): no VRAM, no GPU model slot.
fn draw_cpu_fit(ui: &Ui, left_center: eframe::egui::Pos2, width: f32) {
    let pal = p();
    let painter = ui.painter();
    let top = left_center.y - 12.0;
    painter.text(
        pos2(left_center.x, top),
        Align2::LEFT_CENTER,
        "No VRAM",
        mono_font(type_scale::CAPTION),
        pal.text,
    );
    painter.text(
        pos2(left_center.x + width, top),
        Align2::RIGHT_CENTER,
        "Runs on CPU",
        semibold_font(type_scale::CAPTION),
        fit_color(VramFitLevel::FullGpu),
    );
    painter.text(
        pos2(left_center.x, left_center.y + 9.0),
        Align2::LEFT_CENTER,
        "no GPU model slot",
        regular_font(type_scale::CAPTION),
        pal.text_3,
    );
}

/// Proportional VRAM-fit gauge: required memory vs GPU capacity with a 100% marker.
fn draw_fit_gauge(
    ui: &Ui,
    left_center: eframe::egui::Pos2,
    width: f32,
    required: u64,
    total: u64,
    fit: VramFitLevel,
    fit_label: &str,
) {
    let pal = p();
    let painter = ui.painter();
    let col = fit_color(fit);
    let top = left_center.y - 12.0;
    let label = format!("{} VRAM", format_bytes(required));
    painter.text(
        pos2(left_center.x, top),
        Align2::LEFT_CENTER,
        label,
        mono_font(type_scale::CAPTION),
        pal.text,
    );
    painter.text(
        pos2(left_center.x + width, top),
        Align2::RIGHT_CENTER,
        fit_label,
        semibold_font(type_scale::CAPTION),
        col,
    );
    let bar = Rect::from_min_size(pos2(left_center.x, left_center.y + 6.0), vec2(width, 6.0));
    painter.rect_filled(bar, CornerRadius::same(3), pal.line_soft);
    if total == 0 {
        return;
    }
    let ratio = required as f32 / total as f32;
    // Scale: 0..150% so overflow stays visible; the 100% mark is a tick.
    let scale = 1.5;
    let fw = (bar.width() * (ratio / scale)).clamp(3.0, bar.width());
    painter.rect_filled(
        Rect::from_min_size(bar.min, vec2(fw, bar.height())),
        CornerRadius::same(3),
        col,
    );
    let tick_x = bar.left() + bar.width() / scale;
    painter.line_segment(
        [
            pos2(tick_x, bar.top() - 3.0),
            pos2(tick_x, bar.bottom() + 3.0),
        ],
        Stroke::new(1.5, pal.text_2),
    );
    if ratio > scale {
        // Overflow chevrons at the end of the bar.
        for k in 0..2 {
            let cx = bar.right() - 4.0 - k as f32 * 5.0;
            painter.line_segment(
                [pos2(cx - 2.0, bar.top()), pos2(cx + 1.0, bar.center().y)],
                Stroke::new(1.2, pal.surface),
            );
            painter.line_segment(
                [pos2(cx + 1.0, bar.center().y), pos2(cx - 2.0, bar.bottom())],
                Stroke::new(1.2, pal.surface),
            );
        }
    }
}

fn fit_text(fit: VramFitLevel) -> &'static str {
    match fit {
        VramFitLevel::FullGpu => "Fits on GPU",
        VramFitLevel::PartialOffload => "Partial offload",
        VramFitLevel::NvmeStreaming => "NVMe stream",
        VramFitLevel::TooLarge => "Too large",
        VramFitLevel::Unknown => "Unknown",
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Discover
// ─────────────────────────────────────────────────────────────────────────────

fn draw_discover(app: &mut EnifApp, ui: &mut Ui, h: f32) {
    let pal = p();
    let w = ui.available_width();
    let search_h = 40.0;

    // Search hero.
    let mut submit = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        let resp = text_field(
            ui,
            &mut app.hf_query,
            "Search GGUF models by family, or paste an exact org/repo",
            w - 120.0,
            FieldOpts {
                icon: Some(IconKind::Search),
                height: Some(search_h),
                ..Default::default()
            },
        );
        if resp.lost_focus() && ui.input(|i| i.key_pressed(eframe::egui::Key::Enter)) {
            submit = true;
        }
        if button_h(
            ui,
            Btn::Primary,
            None,
            if app.hf_searching {
                "Searching…"
            } else {
                "Search"
            },
            search_h,
            110.0,
        )
        .clicked()
        {
            submit = true;
        }
    });
    ui.add_space(10.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.label(
            eframe::egui::RichText::new("Popular")
                .font(regular_font(type_scale::LABEL))
                .color(pal.text_3),
        );
        ui.add_space(4.0);
        for fam in FAMILIES {
            if chip(ui, fam, app.hf_query == fam).clicked() {
                app.hf_query = fam.to_string();
                submit = true;
            }
        }
    });
    if submit {
        app.trigger_hf_search();
    }
    let mut used = search_h + 10.0 + 28.0 + metrics::GAP;
    if let Some(err) = app.hf_error.clone() {
        ui.add_space(8.0);
        ui.label(
            eframe::egui::RichText::new(err)
                .font(regular_font(type_scale::LABEL))
                .color(pal.red),
        );
        used += 26.0;
    }
    ui.add_space(metrics::GAP);

    let ph = (h - used).max(MIN_PANEL_H);
    let origin = ui.cursor().min;
    let left_w = (w * 0.34).clamp(300.0, 400.0);
    let left = Rect::from_min_size(origin, vec2(left_w, ph));
    let right = Rect::from_min_max(
        pos2(left.right() + metrics::GAP, origin.y),
        pos2(origin.x + w, origin.y + ph),
    );

    let mut pick: Option<String> = None;
    panel_at(ui, left, |ui| {
        let sub = if app.hf_searching {
            "searching…".to_string()
        } else {
            format!("{} results", app.hf_results.len())
        };
        panel_header(ui, "Repositories", Some(&sub), |_| {});
        ui.add_space(8.0);
        if app.hf_results.is_empty() && !app.hf_searching {
            ui.add_space(40.0);
            empty_state(
                ui,
                IconKind::Search,
                "Search the model hub",
                "Try a family above or paste org/repo.",
            );
            return;
        }
        ScrollArea::vertical()
            .id_salt("repo_rows")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                for repo in &app.hf_results {
                    let selected = app.hf_selected_repo.as_deref() == Some(repo.id.as_str());
                    let (r, resp) = ui.allocate_exact_size(
                        vec2(ui.available_width(), REPO_ROW_H),
                        Sense::click(),
                    );
                    let resp = resp.on_hover_cursor(eframe::egui::CursorIcon::PointingHand);
                    if resp.clicked() {
                        pick = Some(repo.id.clone());
                    }
                    let painter = ui.painter();
                    if selected {
                        painter.rect(
                            r,
                            CornerRadius::same(8),
                            alpha(pal.accent, 0.09),
                            Stroke::new(1.0, alpha(pal.accent, 0.45)),
                            StrokeKind::Inside,
                        );
                    } else if resp.hovered() {
                        painter.rect_filled(r, CornerRadius::same(8), alpha(pal.hover, 0.6));
                    }
                    let x = r.left() + 12.0;
                    let name = short_model_name(&repo.id);
                    let nr = paint_text_fit(
                        painter,
                        pos2(x, r.top() + 19.0),
                        Align2::LEFT_CENTER,
                        name,
                        semibold_font(type_scale::BODY),
                        pal.text,
                        r.width() - 80.0,
                    );
                    if repo.gated {
                        let g = painter.layout_no_wrap(
                            "GATED".into(),
                            semibold_font(type_scale::CAPTION - 1.0),
                            pal.amber,
                        );
                        let tr = Rect::from_min_size(
                            pos2(nr.right() + 8.0, nr.center().y - 9.0),
                            vec2(g.size().x + 10.0, 18.0),
                        );
                        painter.rect_filled(tr, CornerRadius::same(4), pal.amber_soft);
                        painter.galley(
                            pos2(tr.left() + 5.0, tr.center().y - g.size().y / 2.0),
                            g,
                            pal.amber,
                        );
                    }
                    let y2 = r.top() + 40.0;
                    let mut cx = x;
                    if let Some(org) = model_org(&repo.id) {
                        let g = painter.layout_no_wrap(
                            org.to_string(),
                            regular_font(type_scale::LABEL),
                            pal.text_3,
                        );
                        let gw = g.size().x;
                        painter.galley(pos2(cx, y2 - g.size().y / 2.0), g, pal.text_3);
                        cx += gw + 14.0;
                    }
                    draw_icon(
                        painter,
                        pos2(cx + 5.0, y2),
                        11.0,
                        IconKind::Download,
                        pal.text_3,
                    );
                    let g = painter.layout_no_wrap(
                        format_count(repo.downloads),
                        mono_font(type_scale::CAPTION),
                        pal.text_2,
                    );
                    let gw = g.size().x;
                    painter.galley(pos2(cx + 14.0, y2 - g.size().y / 2.0), g, pal.text_2);
                    cx += 14.0 + gw + 14.0;
                    draw_icon(
                        painter,
                        pos2(cx + 5.0, y2),
                        11.0,
                        IconKind::Heart,
                        pal.text_3,
                    );
                    let g = painter.layout_no_wrap(
                        format_count(repo.likes),
                        mono_font(type_scale::CAPTION),
                        pal.text_2,
                    );
                    painter.galley(pos2(cx + 14.0, y2 - g.size().y / 2.0), g, pal.text_2);
                    if let Some(date) = &repo.last_modified {
                        painter.text(
                            pos2(r.right() - 12.0, y2),
                            Align2::RIGHT_CENTER,
                            date,
                            mono_font(type_scale::CAPTION),
                            pal.text_3,
                        );
                    }
                }
            });
    });
    if let Some(repo) = pick {
        app.select_hf_repo(repo);
    }

    let mut start: Option<HfGgufOption> = None;
    panel_at(ui, right, |ui| {
        let title = "Quantizations";
        let sub = app
            .hf_selected_repo
            .as_deref()
            .map(short_model_name)
            .unwrap_or("select a repository")
            .to_string();
        panel_header(ui, title, Some(&sub), |_| {});
        ui.add_space(8.0);
        if app.hf_loading_files {
            ui.add_space(40.0);
            empty_state(
                ui,
                IconKind::Refresh,
                "Fetching file list…",
                "Reading GGUF files and sizes from the hub.",
            );
            return;
        }
        if app.hf_selected_files.is_empty() {
            ui.add_space(40.0);
            empty_state(
                ui,
                IconKind::Models,
                "No repository selected",
                "Pick one on the left to compare quantizations and GPU fit before downloading.",
            );
            return;
        }
        let w = ui.available_width();
        let total_vram = app.hardware.total_vram_bytes();
        let total_ram = app.hardware.ram_total_bytes;
        let quant_w = 82.0;
        let fit_w = (w * 0.3).clamp(180.0, 230.0);
        let act_w = 124.0;
        let file_w = w - quant_w - fit_w - act_w;
        let head = ui.allocate_exact_size(vec2(w, 22.0), Sense::hover()).0;
        let painter = ui.painter().clone();
        for (t, x, a) in [
            ("QUANT", head.left() + 4.0, Align2::LEFT_CENTER),
            ("FILE", head.left() + quant_w, Align2::LEFT_CENTER),
            (
                "GPU FIT",
                head.left() + quant_w + file_w + 12.0,
                Align2::LEFT_CENTER,
            ),
        ] {
            painter.text(
                pos2(x, head.center().y),
                a,
                t,
                semibold_font(type_scale::OVERLINE),
                pal.text_3,
            );
        }
        painter.line_segment(
            [head.left_bottom(), head.right_bottom()],
            Stroke::new(1.0, pal.line_soft),
        );
        ScrollArea::vertical()
            .id_salt("quant_rows")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                for opt in &app.hf_selected_files {
                    let (r, resp) = ui.allocate_exact_size(vec2(w, QUANT_ROW_H), Sense::hover());
                    let painter = ui.painter();
                    if resp.hovered() {
                        painter.rect_filled(
                            r.shrink2(vec2(0.0, 2.0)),
                            CornerRadius::same(6),
                            alpha(pal.hover, 0.5),
                        );
                    }
                    painter.line_segment(
                        [
                            r.left_bottom() - vec2(0.0, 0.5),
                            r.right_bottom() - vec2(0.0, 0.5),
                        ],
                        Stroke::new(1.0, pal.line_soft),
                    );
                    let fit = opt.estimate_fit(&app.config.default_preset, total_vram, total_ram);
                    let is_aux = opt.is_mmproj || opt.is_auxiliary;
                    let q = if opt.is_mmproj {
                        "MMPROJ"
                    } else if opt.is_auxiliary {
                        "AUX"
                    } else {
                        opt.quant.as_deref().unwrap_or("GGUF")
                    };
                    let (qfg, qbg) = if is_aux {
                        (pal.violet, pal.violet_soft)
                    } else {
                        (pal.accent, pal.accent_soft)
                    };
                    let g = painter.layout_no_wrap(
                        q.to_string(),
                        semibold_font(type_scale::CAPTION - 0.5),
                        qfg,
                    );
                    let tr = Rect::from_min_size(
                        pos2(r.left() + 4.0, r.center().y - 10.0),
                        vec2(g.size().x + 12.0, 20.0),
                    );
                    painter.rect_filled(tr, CornerRadius::same(4), qbg);
                    painter.galley(
                        pos2(tr.left() + 6.0, tr.center().y - g.size().y / 2.0),
                        g,
                        qfg,
                    );
                    let fx = r.left() + quant_w;
                    paint_text_fit(
                        painter,
                        pos2(fx, r.center().y - 8.0),
                        Align2::LEFT_CENTER,
                        &opt.display_name,
                        regular_font(type_scale::LABEL + 0.5),
                        pal.text,
                        file_w - 12.0,
                    );
                    let shards = if opt.parts.len() > 1 {
                        format!("{} shards", opt.parts.len())
                    } else {
                        "single file".to_string()
                    };
                    painter.text(
                        pos2(fx, r.center().y + 10.0),
                        Align2::LEFT_CENTER,
                        format!("{}  ·  {shards}", format_bytes(opt.total_bytes)),
                        mono_font(type_scale::CAPTION - 0.5),
                        pal.text_3,
                    );
                    if !is_aux {
                        draw_fit_gauge(
                            ui,
                            pos2(r.left() + quant_w + file_w + 12.0, r.center().y),
                            fit_w - 24.0,
                            fit.total_required_bytes,
                            total_vram,
                            fit.fit,
                            fit_text(fit.fit),
                        );
                    } else {
                        painter.text(
                            pos2(r.left() + quant_w + file_w + 12.0, r.center().y),
                            Align2::LEFT_CENTER,
                            "Auxiliary weight · not standalone",
                            regular_font(type_scale::CAPTION),
                            pal.text_3,
                        );
                    }
                    let ar = Rect::from_min_max(
                        pos2(r.right() - act_w, r.top()),
                        pos2(r.right() - 4.0, r.bottom()),
                    );
                    let mut child = ui.new_child(
                        eframe::egui::UiBuilder::new()
                            .max_rect(ar)
                            .layout(Layout::right_to_left(Align::Center)),
                    );
                    child.push_id(&opt.display_name, |ui| {
                        if button_h(
                            ui,
                            Btn::Secondary,
                            Some(IconKind::Download),
                            "Download",
                            metrics::CONTROL_H_SM + 2.0,
                            112.0,
                        )
                        .clicked()
                        {
                            start = Some(opt.clone());
                        }
                    });
                }
            });
    });
    if let Some(option) = start {
        app.send(BackendCommand::StartDownload(Box::new(option.clone())));
        app.models_subtab = ModelsSubTab::Downloads;
        app.push_toast(format!("Started download: {}", option.display_name), false);
    }
    ui.advance_cursor_after_rect(Rect::from_min_max(
        origin,
        pos2(origin.x + w, origin.y + ph),
    ));
}

// ─────────────────────────────────────────────────────────────────────────────
// Downloads
// ─────────────────────────────────────────────────────────────────────────────

fn draw_downloads(app: &mut EnifApp, ui: &mut Ui, h: f32) {
    let rect = Rect::from_min_size(ui.cursor().min, vec2(ui.available_width(), h));
    panel_at(ui, rect, |ui| {
        let pal = p();
        let active = app.active_download_count();
        let speed: u64 = app
            .downloads
            .iter()
            .filter(|d| d.status == DownloadStatus::Downloading)
            .map(|d| d.speed_bytes_per_sec)
            .sum();
        let sub = if active > 0 {
            format!("{active} active  ·  {}/s", format_bytes(speed))
        } else {
            format!("{} total", app.downloads.len())
        };
        panel_header(ui, "Download queue", Some(&sub), |ui| {
            if button_sm(ui, Btn::Ghost, Some(IconKind::Trash), "Clear finished").clicked() {
                app.send(BackendCommand::ClearFinishedDownloads);
            }
        });
        ui.add_space(10.0);

        if app.downloads.is_empty() {
            ui.add_space(60.0);
            empty_state(
                ui,
                IconKind::Download,
                "Nothing downloading",
                "Downloads from Discover appear here with live speed and ETA.",
            );
            return;
        }

        let mut pause = None;
        let mut resume = None;
        let mut cancel = None;
        ScrollArea::vertical()
            .id_salt("dl_rows")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                for dl in &app.downloads {
                    let w = ui.available_width();
                    let (r, _) = ui.allocate_exact_size(vec2(w, DL_ROW_H), Sense::hover());
                    let painter = ui.painter().clone();
                    painter.line_segment(
                        [
                            r.left_bottom() - vec2(0.0, 0.5),
                            r.right_bottom() - vec2(0.0, 0.5),
                        ],
                        Stroke::new(1.0, pal.line_soft),
                    );

                    let (label, fg, bg) = match &dl.status {
                        DownloadStatus::Queued => ("Queued", pal.text_2, pal.raised),
                        DownloadStatus::Downloading => ("Downloading", pal.accent, pal.accent_soft),
                        DownloadStatus::Paused => ("Paused", pal.amber, pal.amber_soft),
                        DownloadStatus::Verifying => {
                            ("Verifying SHA-256", pal.violet, pal.violet_soft)
                        }
                        DownloadStatus::Completed => ("Completed", pal.green, pal.green_soft),
                        DownloadStatus::Cancelled => ("Cancelled", pal.text_3, pal.raised),
                        DownloadStatus::Failed(_) => ("Failed", pal.red, pal.red_soft),
                    };
                    let tile =
                        Rect::from_min_size(pos2(r.left() + 2.0, r.top() + 14.0), vec2(36.0, 36.0));
                    painter.rect_filled(tile, CornerRadius::same(9), bg);
                    draw_icon(
                        &painter,
                        tile.center(),
                        16.0,
                        if dl.status == DownloadStatus::Completed {
                            IconKind::Check
                        } else {
                            IconKind::Download
                        },
                        fg,
                    );

                    let x = tile.right() + 14.0;
                    let actions_w = 80.0;
                    let stats_w = 230.0;
                    let text_w = r.right() - x - actions_w - stats_w;
                    let nr = paint_text_fit(
                        &painter,
                        pos2(x, r.top() + 22.0),
                        Align2::LEFT_CENTER,
                        &dl.display_name,
                        semibold_font(type_scale::BODY),
                        pal.text,
                        text_w - 120.0,
                    );
                    let mut tx = nr.right() + 10.0;
                    for (t, tfg, tbg) in [
                        (
                            dl.quant.clone().unwrap_or_default(),
                            pal.accent,
                            pal.accent_soft,
                        ),
                        (label.to_string(), fg, bg),
                    ] {
                        if t.is_empty() {
                            continue;
                        }
                        let g = painter.layout_no_wrap(
                            t,
                            semibold_font(type_scale::CAPTION - 1.0),
                            tfg,
                        );
                        let tr = Rect::from_min_size(
                            pos2(tx, r.top() + 13.0),
                            vec2(g.size().x + 10.0, 18.0),
                        );
                        painter.rect_filled(tr, CornerRadius::same(4), tbg);
                        painter.galley(
                            pos2(tr.left() + 5.0, tr.center().y - g.size().y / 2.0),
                            g,
                            tfg,
                        );
                        tx = tr.right() + 5.0;
                    }
                    paint_text_fit(
                        &painter,
                        pos2(x, r.top() + 42.0),
                        Align2::LEFT_CENTER,
                        &dl.repo_id,
                        regular_font(type_scale::LABEL),
                        pal.text_3,
                        text_w,
                    );

                    let bar = Rect::from_min_max(
                        pos2(x, r.top() + 60.0),
                        pos2(r.right() - actions_w - 16.0, r.top() + 66.0),
                    );
                    let col = match dl.status {
                        DownloadStatus::Completed => pal.green,
                        DownloadStatus::Paused => pal.amber,
                        DownloadStatus::Failed(_) => pal.red,
                        _ => pal.accent,
                    };
                    let frac = if dl.status == DownloadStatus::Verifying {
                        None
                    } else {
                        Some(dl.progress())
                    };
                    paint_progress(ui, bar, frac, col, pal.line_soft);

                    // Right-aligned stats.
                    let sx = bar.right();
                    painter.text(
                        pos2(sx, r.top() + 22.0),
                        Align2::RIGHT_CENTER,
                        format!(
                            "{} / {}  ·  {:.0}%",
                            format_bytes(dl.downloaded_bytes),
                            format_bytes(dl.total_bytes),
                            dl.progress() * 100.0
                        ),
                        mono_font(type_scale::LABEL - 0.5),
                        pal.text,
                    );
                    let detail = if let DownloadStatus::Failed(err) = &dl.status {
                        err.clone()
                    } else if dl.speed_bytes_per_sec > 0 && dl.status == DownloadStatus::Downloading
                    {
                        let remaining = dl.total_bytes.saturating_sub(dl.downloaded_bytes);
                        format!(
                            "{}/s  ·  {} left",
                            format_bytes(dl.speed_bytes_per_sec),
                            format_eta(remaining / dl.speed_bytes_per_sec.max(1))
                        )
                    } else {
                        String::new()
                    };
                    painter.text(
                        pos2(sx, r.top() + 42.0),
                        Align2::RIGHT_CENTER,
                        detail,
                        mono_font(type_scale::CAPTION),
                        if matches!(dl.status, DownloadStatus::Failed(_)) {
                            pal.red
                        } else {
                            pal.text_2
                        },
                    );

                    let ar = Rect::from_min_max(pos2(r.right() - actions_w, r.top()), r.max);
                    vline(&painter, ar.left() + 4.0, r.top() + 18.0, r.bottom() - 18.0);
                    let mut child = ui.new_child(
                        eframe::egui::UiBuilder::new()
                            .max_rect(ar)
                            .layout(Layout::right_to_left(Align::Center)),
                    );
                    child.spacing_mut().item_spacing.x = 2.0;
                    child.push_id(dl.id, |ui| match &dl.status {
                        DownloadStatus::Downloading | DownloadStatus::Queued => {
                            if icon_button(ui, IconKind::Close, "Cancel", 30.0).clicked() {
                                cancel = Some(dl.id);
                            }
                            if icon_button(ui, IconKind::Pause, "Pause", 30.0).clicked() {
                                pause = Some(dl.id);
                            }
                        }
                        DownloadStatus::Paused | DownloadStatus::Failed(_) => {
                            if icon_button(ui, IconKind::Close, "Cancel", 30.0).clicked() {
                                cancel = Some(dl.id);
                            }
                            if icon_button(ui, IconKind::Play, "Resume", 30.0).clicked() {
                                resume = Some(dl.id);
                            }
                        }
                        _ => {}
                    });
                }
            });
        if let Some(id) = pause {
            app.send(BackendCommand::PauseDownload(id));
        }
        if let Some(id) = resume {
            app.send(BackendCommand::ResumeDownload(id));
        }
        if let Some(id) = cancel {
            app.send(BackendCommand::CancelDownload(id));
        }
    });
}
