//! Models: local library, model hub discovery, download queue and model conversion.

use eframe::egui::{
    Align, Align2, CornerRadius, CursorIcon, Layout, Rect, RichText, ScrollArea, Sense, Stroke,
    StrokeKind, Ui, pos2, vec2,
};
use enif_core::{
    ConversionKind, ModelEngine, QuantRecipe, SUPPORTED_GGUF_QUANTS, SafetensorsOutType,
    VramFitLevel, estimate_model_vram, estimate_vram_fit, format_bytes, format_params,
};
use enif_hf::{
    DownloadStatus, HfGgufOption, HfRepoSearchResult, HfSearchDirection, HfSearchFormat,
    HfSearchSort,
};
use enif_server::converter::ConvertPhase;

use super::{
    fit_color, fit_soft, format_count, format_eta, model_org, short_model_name, slot_index,
};
use crate::app::{EnifApp, ModelsSubTab, NavTab};
use crate::backend::BackendCommand;
use crate::theme::{
    alpha, metrics, mono_font, overline, p, regular, regular_font, semibold_font, slot_color,
    type_scale,
};
use crate::widgets::{
    Btn, FieldOpts, IconKind, PAGE_HEADER_H, button, button_h, button_sm, chip, draw_icon,
    dropdown, empty_state, hairline, icon_button, menu_item, page_header, paint_progress,
    paint_text_fit, panel_at, panel_header, place, segmented_h, tab_bar, tag, tag_outline,
    text_field, toggle, vline,
};

const TABS_H: f32 = 36.0;
const LIB_ROW_H: f32 = 66.0;
const REPO_ROW_H: f32 = 64.0;
const QUANT_ROW_H: f32 = 56.0;
const DL_ROW_H: f32 = 84.0;
const REC_STRIP_H: f32 = 84.0;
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
    let active_convert = app.has_active_convert();
    let active_tune = app.has_active_tune();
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
        (
            ModelsSubTab::Convert,
            "Convert",
            if active_convert {
                Some(("running".to_string(), pal.accent))
            } else {
                None
            },
        ),
        (
            ModelsSubTab::Tune,
            "Auto-tune",
            if active_tune {
                Some(("running".to_string(), pal.accent))
            } else {
                None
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
        ModelsSubTab::Convert => draw_convert(app, ui, avail_h),
        ModelsSubTab::Tune => draw_tune_tab(app, ui, avail_h),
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
        let fit_w = (w * 0.24).clamp(180.0, 260.0);
        let act_w = 256.0;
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
        let mut tune_id = None;
        let mut convert_id = None;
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
                    if m.engine == ModelEngine::Mlx {
                        tags.push(("MLX".into(), pal.accent, pal.accent_soft));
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
                            let mut parts = vec!["MLX".to_string(), m.architecture().to_string()];
                            if let Some(l) = m.block_count() {
                                parts.push(format!("{l} layers"));
                            }
                            if let Some(c) = m.context_length() {
                                parts.push(format!("{}K ctx", c / 1024));
                            }
                            parts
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
                        if super::hardware::is_model_tunable(m, &preset, &app.hardware)
                            && icon_button(ui, IconKind::Activity, "Auto-tune model", 28.0)
                                .clicked()
                        {
                            tune_id = Some(m.id.clone());
                        }
                        if m.engine == ModelEngine::LlamaCpp
                            && m.variant_of.is_none()
                            && icon_button(ui, IconKind::Zap, "Quantize model", 28.0).clicked()
                        {
                            convert_id = Some(m.id.clone());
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
        if let Some(id) = tune_id {
            app.open_tune_for_model(&id);
        }
        if let Some(id) = convert_id {
            app.open_convert_for_model(id);
        }
    });
}

// ─────────────────────────────────────────────────────────────────────────────
// Auto-tune tab
// ─────────────────────────────────────────────────────────────────────────────

fn draw_tune_tab(app: &mut EnifApp, ui: &mut Ui, h: f32) {
    let rect = Rect::from_min_size(ui.cursor().min, vec2(ui.available_width(), h));
    panel_at(ui, rect, |ui| {
        let pal = p();
        let tunable: Vec<_> = app
            .local_models
            .iter()
            .filter(|m| {
                let preset = app.config.preset_for(&m.id);
                super::hardware::is_model_tunable(m, &preset, &app.hardware)
            })
            .cloned()
            .collect();

        if tunable.is_empty() {
            panel_header(
                ui,
                "Auto-tune",
                Some("Benchmark load settings and apply the fastest preset"),
                |_| {},
            );
            ui.add_space(60.0);
            empty_state(
                ui,
                IconKind::Activity,
                "No tunable chat models installed",
                "Download a GGUF chat model (or an MLX model on Apple Silicon) from Discover to run auto-tune.",
            );
            ui.add_space(14.0);
            ui.vertical_centered(|ui| {
                if button(ui, Btn::Primary, Some(IconKind::Search), "Discover models").clicked() {
                    app.models_subtab = ModelsSubTab::Discover;
                }
            });
            return;
        }

        let selected_id = app
            .tune_model_id
            .as_deref()
            .filter(|id| tunable.iter().any(|m| m.id == *id))
            .or_else(|| {
                app.tune_status
                    .as_ref()
                    .map(|s| s.model_id.as_str())
                    .filter(|id| tunable.iter().any(|m| m.id == *id))
            })
            .or_else(|| {
                tunable
                    .iter()
                    .find(|m| slot_index(app, &m.id).is_some())
                    .map(|m| m.id.as_str())
            })
            .unwrap_or_else(|| tunable[0].id.as_str())
            .to_string();
        app.tune_model_id = Some(selected_id.clone());
        let selected_model = tunable
            .iter()
            .find(|m| m.id == selected_id)
            .cloned()
            .expect("selected tunable model exists");

        let mut pick_id: Option<String> = None;
        let mut open_preset = false;
        panel_header(
            ui,
            "Auto-tune",
            Some("Benchmark load settings and apply the fastest preset"),
            |ui| {
                if button_sm(ui, Btn::Ghost, Some(IconKind::Sliders), "Edit preset").clicked() {
                    open_preset = true;
                }
                ui.add_space(6.0);
                dropdown(ui, short_model_name(&selected_model.id), 300.0, |ui| {
                    for m in &tunable {
                        let meta = if m.engine == ModelEngine::Mlx {
                            "MLX"
                        } else if m.is_moe() {
                            "MoE"
                        } else {
                            m.quant_display()
                        };
                        if menu_item(ui, short_model_name(&m.id), meta, m.id == selected_model.id)
                            .clicked()
                        {
                            pick_id = Some(m.id.clone());
                        }
                    }
                });
                ui.label(regular("Model", type_scale::LABEL, pal.text_3));
            },
        );
        if let Some(id) = pick_id {
            app.tune_model_id = Some(id);
        }
        if open_preset {
            app.selected_preset_target = Some(selected_model.id.clone());
            app.nav = NavTab::Presets;
            return;
        }

        ui.add_space(10.0);
        ScrollArea::vertical()
            .id_salt("tune_tab_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if let Some(active) = app
                    .tune_status
                    .as_ref()
                    .filter(|s| s.phase == enif_server::tuner::TunePhase::Running)
                    .filter(|s| s.model_id != selected_model.id)
                {
                    let active_id = active.model_id.clone();
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        tag(ui, "RUNNING", pal.amber, pal.amber_soft);
                        ui.label(regular(
                            format!("Auto-tune is currently running for {active_id}."),
                            type_scale::LABEL,
                            pal.text_2,
                        ));
                        if button_sm(ui, Btn::Ghost, None, "View active run").clicked() {
                            app.tune_model_id = Some(active_id);
                        }
                    });
                    ui.add_space(10.0);
                }

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(8.0, 6.0);
                    ui.label(
                        RichText::new(&selected_model.id)
                            .font(mono_font(type_scale::LABEL))
                            .color(pal.text_2),
                    );
                    if slot_index(app, &selected_model.id).is_some() {
                        tag(ui, "LOADED", pal.green, pal.green_soft);
                    }
                    tag(
                        ui,
                        selected_model.quant_display(),
                        pal.accent,
                        pal.accent_soft,
                    );
                    if selected_model.engine == ModelEngine::Mlx {
                        tag(ui, "MLX", pal.violet, pal.violet_soft);
                    }
                    if selected_model.is_moe() {
                        let moe_lbl = match (
                            selected_model.expert_count(),
                            selected_model.expert_used_count(),
                        ) {
                            (Some(e), Some(a)) => format!("MOE {e}×{a}"),
                            _ => "MOE".into(),
                        };
                        tag(ui, &moe_lbl, pal.violet, pal.violet_soft);
                    }
                    if let Some(ctx) = selected_model.context_length() {
                        tag_outline(ui, &format!("{}K ctx", ctx / 1024));
                    }
                });
                ui.add_space(12.0);
                hairline(ui);
                ui.add_space(12.0);

                let tune_status = app.tune_status.clone();
                let mut tune_cmd: Option<BackendCommand> = None;
                super::hardware::draw_auto_tune(
                    ui,
                    &selected_model,
                    tune_status.as_ref(),
                    &mut tune_cmd,
                );
                if let Some(cmd) = tune_cmd {
                    app.send(cmd);
                }
            });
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
    let label = format_bytes(required);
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

fn sort_label(sort: HfSearchSort) -> &'static str {
    match sort {
        HfSearchSort::Trending => "Trending",
        HfSearchSort::Downloads => "Downloads",
        HfSearchSort::Likes => "Likes",
        HfSearchSort::LastModified => "Last modified",
        HfSearchSort::CreatedAt => "Newest",
        HfSearchSort::Size => "File size",
    }
}

fn smallest_primary_bytes(entry: &HfRepoSearchResult) -> Option<u64> {
    if let Some(total) = entry.safetensors_total_bytes {
        return Some(total);
    }
    entry
        .files
        .iter()
        .filter(|f| !f.is_mmproj && !f.is_auxiliary)
        .map(|f| f.total_bytes)
        .min()
}

fn best_entry_fit(
    entry: &HfRepoSearchResult,
    preset: &enif_core::LoadPreset,
    total_vram: u64,
    total_ram: u64,
    is_mlx: bool,
) -> Option<VramFitLevel> {
    let bytes = smallest_primary_bytes(entry)?;
    if bytes == 0 {
        return None;
    }
    if is_mlx {
        let synthetic = enif_core::LocalModel {
            id: entry.repo.id.clone(),
            display_name: entry.repo.id.clone(),
            path: std::path::PathBuf::new(),
            shard_paths: Vec::new(),
            total_bytes: bytes,
            modified_at: None,
            quant: Some("MLX".to_string()),
            metadata: None,
            mmproj_path: None,
            source_repo: Some(entry.repo.id.clone()),
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            engine: ModelEngine::Mlx,
            sd_components: None,
            onnx: None,
        };
        return Some(estimate_model_vram(&synthetic, preset, total_vram, total_ram).fit);
    }
    Some(estimate_vram_fit(bytes, None, preset, total_vram, total_ram).fit)
}

fn short_date(raw: &str) -> &str {
    raw.split('T').next().unwrap_or(raw)
}

fn fit_rank(fit: Option<VramFitLevel>) -> u8 {
    match fit {
        Some(VramFitLevel::FullGpu) => 0,
        Some(VramFitLevel::PartialOffload) => 1,
        Some(VramFitLevel::NvmeStreaming) => 2,
        Some(VramFitLevel::TooLarge) => 3,
        Some(VramFitLevel::Unknown) | None => 4,
    }
}

fn build_recommendations<'a>(
    entries: &'a [HfRepoSearchResult],
    preset: &enif_core::LoadPreset,
    total_vram: u64,
    total_ram: u64,
    is_safetensors: bool,
    is_mlx: bool,
) -> Vec<&'a HfRepoSearchResult> {
    let mut candidates: Vec<&HfRepoSearchResult> =
        entries.iter().filter(|e| e.repo.downloads > 0).collect();
    candidates.sort_by(|a, b| {
        let ga = u8::from(a.repo.gated);
        let gb = u8::from(b.repo.gated);
        let fa = if is_safetensors {
            0
        } else {
            fit_rank(best_entry_fit(a, preset, total_vram, total_ram, is_mlx))
        };
        let fb = if is_safetensors {
            0
        } else {
            fit_rank(best_entry_fit(b, preset, total_vram, total_ram, is_mlx))
        };
        fa.cmp(&fb)
            .then_with(|| ga.cmp(&gb))
            .then_with(|| b.repo.downloads.cmp(&a.repo.downloads))
            .then_with(|| b.repo.likes.cmp(&a.repo.likes))
            .then_with(|| {
                b.repo
                    .last_modified
                    .as_deref()
                    .cmp(&a.repo.last_modified.as_deref())
            })
    });
    candidates.into_iter().take(3).collect()
}

fn draw_discover(app: &mut EnifApp, ui: &mut Ui, h: f32) {
    let pal = p();
    let w = ui.available_width();
    let search_h = 40.0;
    let is_safetensors = app.hf_format == HfSearchFormat::Safetensors;
    let total_vram = app.hardware.total_vram_bytes();
    let total_ram = app.hardware.ram_total_bytes;

    // Search hero.
    let mut submit = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let has_clear = !app.hf_query.is_empty();
        let clear_w = if has_clear { 76.0 } else { 0.0 };
        let field_w = (w - 110.0 - clear_w - if has_clear { 16.0 } else { 8.0 }).max(200.0);
        let hint = if is_safetensors {
            "Search Safetensors checkpoints to inspect & convert, or paste org/repo"
        } else if app.hf_format == HfSearchFormat::Mlx {
            "Search pre-quantized MLX repositories for Apple Silicon, or paste org/repo"
        } else {
            "Search GGUF models by family, or paste an exact org/repo"
        };
        let resp = text_field(
            ui,
            &mut app.hf_query,
            hint,
            field_w,
            FieldOpts {
                icon: Some(IconKind::Search),
                height: Some(search_h),
                ..Default::default()
            },
        );
        if resp.lost_focus() && ui.input(|i| i.key_pressed(eframe::egui::Key::Enter)) {
            submit = true;
        }
        if has_clear
            && button_h(
                ui,
                Btn::Ghost,
                Some(IconKind::Close),
                "Clear",
                search_h,
                76.0,
            )
            .clicked()
        {
            app.hf_query.clear();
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

    // Format / Sort / Direction toolbar.
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        if segmented_h(
            ui,
            "hf_format",
            &mut app.hf_format,
            &[
                (HfSearchFormat::Gguf, "GGUF"),
                (HfSearchFormat::Safetensors, "Safetensors"),
                (HfSearchFormat::Mlx, "MLX"),
            ],
            metrics::CONTROL_H_SM,
        ) {
            app.hf_selected_repo = None;
            app.hf_selected_files.clear();
            submit = true;
        }
        ui.add_space(4.0);
        ui.label(regular("Sort", type_scale::LABEL, pal.text_3));
        dropdown(ui, sort_label(app.hf_sort), 148.0, |ui| {
            for opt in [
                HfSearchSort::Trending,
                HfSearchSort::Downloads,
                HfSearchSort::Likes,
                HfSearchSort::LastModified,
                HfSearchSort::CreatedAt,
                HfSearchSort::Size,
            ] {
                if menu_item(ui, sort_label(opt), "", app.hf_sort == opt).clicked() {
                    app.hf_sort = opt;
                    submit = true;
                }
            }
        });
        if segmented_h(
            ui,
            "hf_dir",
            &mut app.hf_direction,
            &[
                (HfSearchDirection::Desc, "Desc"),
                (HfSearchDirection::Asc, "Asc"),
            ],
            metrics::CONTROL_H_SM,
        ) {
            submit = true;
        }
    });
    ui.add_space(8.0);

    // Popular family chips.
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.label(
            RichText::new("Popular")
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
        app.trigger_hf_search_detailed();
    }
    let mut used = search_h + 10.0 + metrics::CONTROL_H + 8.0 + 26.0 + metrics::GAP;
    if let Some(err) = app.hf_error.clone() {
        ui.add_space(8.0);
        ui.label(
            RichText::new(err)
                .font(regular_font(type_scale::LABEL))
                .color(pal.red),
        );
        used += 26.0;
    }

    // Build effective entry list (fallback to hf_results for compatibility).
    let entries: Vec<HfRepoSearchResult> = if !app.hf_detailed_results.is_empty() {
        app.hf_detailed_results.clone()
    } else {
        app.hf_results
            .iter()
            .cloned()
            .map(|repo| HfRepoSearchResult {
                repo,
                files: Vec::new(),
                files_error: false,
                safetensors_total_bytes: None,
                safetensors_count: None,
            })
            .collect()
    };

    let mut pick: Option<String> = None;
    let mut open_convert_repo: Option<String> = None;

    // Smart hardware-aware Recommendations strip.
    let is_mlx = app.hf_format == HfSearchFormat::Mlx;
    let recs = build_recommendations(
        &entries,
        &app.config.default_preset,
        total_vram,
        total_ram,
        is_safetensors,
        is_mlx,
    );
    if !recs.is_empty() {
        ui.add_space(metrics::GAP);
        let strip_origin = ui.cursor().min;
        let strip_w = w;
        let gap = 10.0;
        let count = recs.len();
        let card_w = (strip_w - gap * (count as f32 - 1.0)) / count as f32;
        ui.painter().text(
            pos2(strip_origin.x, strip_origin.y + 6.0),
            Align2::LEFT_CENTER,
            if is_safetensors {
                "RECOMMENDED CHECKPOINTS"
            } else {
                "RECOMMENDED FOR YOUR HARDWARE"
            },
            semibold_font(type_scale::OVERLINE),
            pal.text_3,
        );
        let cards_y = strip_origin.y + 18.0;
        let card_h = REC_STRIP_H - 18.0;
        for (i, entry) in recs.iter().enumerate() {
            let repo = &entry.repo;
            let cr = Rect::from_min_size(
                pos2(strip_origin.x + i as f32 * (card_w + gap), cards_y),
                vec2(card_w, card_h),
            );
            let id = ui.scope_id().with(("rec_card", &repo.id));
            let resp = ui
                .interact(cr, id, Sense::click())
                .on_hover_cursor(CursorIcon::PointingHand);
            let selected = app.hf_selected_repo.as_deref() == Some(repo.id.as_str());
            let painter = ui.painter();
            painter.rect(
                cr,
                CornerRadius::same(8),
                if selected {
                    alpha(pal.accent, 0.10)
                } else if resp.hovered() {
                    pal.hover
                } else {
                    pal.surface
                },
                Stroke::new(
                    1.0,
                    if selected {
                        alpha(pal.accent, 0.5)
                    } else if resp.hovered() {
                        pal.line_strong
                    } else {
                        pal.line
                    },
                ),
                StrokeKind::Inside,
            );
            let pad = 12.0;
            let fit = (!is_safetensors)
                .then(|| {
                    best_entry_fit(
                        entry,
                        &app.config.default_preset,
                        total_vram,
                        total_ram,
                        is_mlx,
                    )
                })
                .flatten();
            let badge_reserve = if fit.is_some() || is_safetensors {
                86.0
            } else {
                0.0
            };
            paint_text_fit(
                painter,
                pos2(cr.left() + pad, cr.top() + 20.0),
                Align2::LEFT_CENTER,
                short_model_name(&repo.id),
                semibold_font(type_scale::BODY),
                pal.text,
                cr.width() - pad * 2.0 - badge_reserve,
            );
            if let Some(f) = fit {
                let lbl = match f {
                    VramFitLevel::FullGpu => "FITS GPU",
                    VramFitLevel::PartialOffload => "PARTIAL",
                    VramFitLevel::NvmeStreaming => "STREAM",
                    VramFitLevel::TooLarge => "LARGE",
                    VramFitLevel::Unknown => {
                        if app.hf_format == HfSearchFormat::Mlx {
                            "MLX"
                        } else {
                            "GGUF"
                        }
                    }
                };
                let g = painter.layout_no_wrap(
                    lbl.to_string(),
                    semibold_font(type_scale::CAPTION - 1.0),
                    fit_color(f),
                );
                let br = Rect::from_min_size(
                    pos2(cr.right() - pad - g.size().x - 10.0, cr.top() + 11.0),
                    vec2(g.size().x + 10.0, 18.0),
                );
                painter.rect_filled(br, CornerRadius::same(4), fit_soft(f));
                painter.galley(
                    pos2(br.left() + 5.0, br.center().y - g.size().y / 2.0),
                    g,
                    fit_color(f),
                );
            } else if is_safetensors {
                let g = painter.layout_no_wrap(
                    "CONVERT →".to_string(),
                    semibold_font(type_scale::CAPTION - 1.0),
                    pal.accent,
                );
                let br = Rect::from_min_size(
                    pos2(cr.right() - pad - g.size().x - 10.0, cr.top() + 11.0),
                    vec2(g.size().x + 10.0, 18.0),
                );
                painter.rect_filled(br, CornerRadius::same(4), pal.accent_soft);
                painter.galley(
                    pos2(br.left() + 5.0, br.center().y - g.size().y / 2.0),
                    g,
                    pal.accent,
                );
            }
            let mut meta = Vec::new();
            if let Some(b) = smallest_primary_bytes(entry) {
                meta.push(format_bytes(b));
            }
            if let Some(d) = repo.last_modified.as_deref() {
                meta.push(short_date(d).to_string());
            }
            meta.push(format!("{} dl", format_count(repo.downloads)));
            meta.push(format!("{} ♥", format_count(repo.likes)));
            paint_text_fit(
                painter,
                pos2(cr.left() + pad, cr.top() + 44.0),
                Align2::LEFT_CENTER,
                &meta.join("  ·  "),
                mono_font(type_scale::CAPTION),
                pal.text_3,
                cr.width() - pad * 2.0,
            );
            if resp.clicked() {
                if is_safetensors {
                    open_convert_repo = Some(repo.id.clone());
                } else {
                    pick = Some(repo.id.clone());
                }
            }
        }
        ui.advance_cursor_after_rect(Rect::from_min_size(
            strip_origin,
            vec2(strip_w, REC_STRIP_H),
        ));
        used += REC_STRIP_H + metrics::GAP;
    }

    ui.add_space(metrics::GAP);

    let ph = (h - used).max(MIN_PANEL_H);
    let origin = ui.cursor().min;
    let left_w = (w * 0.42).clamp(340.0, 480.0);
    let left = Rect::from_min_size(origin, vec2(left_w, ph));
    let right = Rect::from_min_max(
        pos2(left.right() + metrics::GAP, origin.y),
        pos2(origin.x + w, origin.y + ph),
    );

    panel_at(ui, left, |ui| {
        let sub = if app.hf_searching {
            "searching…".to_string()
        } else {
            format!("{} results", entries.len())
        };
        panel_header(ui, "Repositories", Some(&sub), |_| {});
        ui.add_space(8.0);
        if entries.is_empty() && !app.hf_searching {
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
                for entry in &entries {
                    let repo = &entry.repo;
                    let selected = app.hf_selected_repo.as_deref() == Some(repo.id.as_str());
                    let (r, resp) = ui.allocate_exact_size(
                        vec2(ui.available_width(), REPO_ROW_H),
                        Sense::click(),
                    );
                    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);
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
                    let fit = (!is_safetensors)
                        .then(|| {
                            best_entry_fit(
                                entry,
                                &app.config.default_preset,
                                total_vram,
                                total_ram,
                                is_mlx,
                            )
                        })
                        .flatten();
                    let right_badge_w = if fit.is_some() || repo.gated {
                        92.0
                    } else {
                        12.0
                    };
                    let nr = paint_text_fit(
                        painter,
                        pos2(x, r.top() + 20.0),
                        Align2::LEFT_CENTER,
                        name,
                        semibold_font(type_scale::BODY),
                        pal.text,
                        r.width() - 24.0 - right_badge_w,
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
                    if let Some(f) = fit {
                        let lbl = match f {
                            VramFitLevel::FullGpu => "FITS GPU",
                            VramFitLevel::PartialOffload => "PARTIAL",
                            VramFitLevel::NvmeStreaming => "STREAM",
                            VramFitLevel::TooLarge => "LARGE",
                            VramFitLevel::Unknown => {
                                if is_mlx {
                                    "MLX"
                                } else {
                                    "GGUF"
                                }
                            }
                        };
                        let g = painter.layout_no_wrap(
                            lbl.to_string(),
                            semibold_font(type_scale::CAPTION - 1.0),
                            fit_color(f),
                        );
                        let br = Rect::from_min_size(
                            pos2(r.right() - 12.0 - g.size().x - 10.0, r.top() + 11.0),
                            vec2(g.size().x + 10.0, 18.0),
                        );
                        painter.rect_filled(br, CornerRadius::same(4), fit_soft(f));
                        painter.galley(
                            pos2(br.left() + 5.0, br.center().y - g.size().y / 2.0),
                            g,
                            fit_color(f),
                        );
                    }
                    let y2 = r.top() + 43.0;
                    let mut cx = x;
                    if let Some(org) = model_org(&repo.id) {
                        let g = painter.layout_no_wrap(
                            org.to_string(),
                            regular_font(type_scale::LABEL),
                            pal.text_3,
                        );
                        let gw = g.size().x;
                        painter.galley(pos2(cx, y2 - g.size().y / 2.0), g, pal.text_3);
                        cx += gw + 10.0;
                    }
                    if let Some(bytes) = smallest_primary_bytes(entry) {
                        let txt = if let Some(n) = entry.safetensors_count {
                            format!("{} ({n}f)", format_bytes(bytes))
                        } else {
                            format_bytes(bytes)
                        };
                        let g =
                            painter.layout_no_wrap(txt, mono_font(type_scale::CAPTION), pal.text_2);
                        let gw = g.size().x;
                        painter.galley(pos2(cx, y2 - g.size().y / 2.0), g, pal.text_2);
                        cx += gw + 10.0;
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
                    cx += 14.0 + gw + 10.0;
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
                            short_date(date),
                            mono_font(type_scale::CAPTION),
                            pal.text_3,
                        );
                    }
                }
            });
    });
    if let Some(repo) = pick {
        if is_safetensors {
            app.hf_selected_repo = Some(repo);
        } else {
            app.select_hf_repo(repo);
        }
    }

    let mut start: Option<HfGgufOption> = None;
    panel_at(ui, right, |ui| {
        if is_safetensors {
            let selected = app
                .hf_selected_repo
                .as_deref()
                .and_then(|id| entries.iter().find(|e| e.repo.id == id));
            let sub = selected
                .map(|e| short_model_name(&e.repo.id))
                .unwrap_or("select a checkpoint");
            panel_header(ui, "Safetensors checkpoint", Some(sub), |_| {});
            ui.add_space(12.0);
            let Some(entry) = selected else {
                ui.add_space(40.0);
                empty_state(
                    ui,
                    IconKind::Models,
                    "No checkpoint selected",
                    "Pick a Safetensors repository on the left to inspect shards or convert to GGUF / MLX.",
                );
                return;
            };
            let repo = &entry.repo;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(
                    RichText::new(&repo.id)
                        .font(semibold_font(type_scale::TITLE - 1.0))
                        .color(pal.text),
                );
                if repo.gated {
                    tag(ui, "GATED", pal.amber, pal.amber_soft);
                }
            });
            ui.add_space(10.0);
            let total_txt = entry
                .safetensors_total_bytes
                .map(format_bytes)
                .unwrap_or_else(|| "Inspect to compute".into());
            let files_txt = entry
                .safetensors_count
                .map(|n| format!("{n} shards"))
                .unwrap_or_else(|| "Unknown".into());
            let date_txt = repo.last_modified.as_deref().map(short_date).unwrap_or("—");
            for (k, v) in [
                ("Total size", total_txt),
                ("Safetensors files", files_txt),
                ("Downloads", format_count(repo.downloads)),
                ("Likes", format_count(repo.likes)),
                ("Last modified", date_txt.to_string()),
            ] {
                ui.horizontal(|ui| {
                    ui.label(regular(k, type_scale::LABEL, pal.text_3));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(v)
                                .font(mono_font(type_scale::LABEL))
                                .color(pal.text),
                        );
                    });
                });
                ui.add_space(6.0);
            }
            ui.add_space(14.0);
            if button(ui, Btn::Primary, Some(IconKind::Zap), "Convert →").clicked() {
                open_convert_repo = Some(repo.id.clone());
            }
            return;
        }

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
    if let Some(repo) = open_convert_repo {
        app.open_convert_for_hf(repo);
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

// ─────────────────────────────────────────────────────────────────────────────
// Convert
// ─────────────────────────────────────────────────────────────────────────────

fn recipe_label(recipe: QuantRecipe) -> &'static str {
    match recipe {
        QuantRecipe::FitServer => "Fit server (auto)",
        QuantRecipe::Standard => "Standard",
        QuantRecipe::SmartMoeDynamic => "Smart MoE Dynamic",
        QuantRecipe::Custom => "Custom",
    }
}

fn phase_style(
    phase: ConvertPhase,
) -> (&'static str, eframe::egui::Color32, eframe::egui::Color32) {
    let pal = p();
    match phase {
        ConvertPhase::Queued => ("QUEUED", pal.text_2, pal.raised),
        ConvertPhase::Downloading => ("DOWNLOADING", pal.accent, pal.accent_soft),
        ConvertPhase::Converting => ("CONVERTING", pal.accent, pal.accent_soft),
        ConvertPhase::Imatrix => ("IMATRIX", pal.violet, pal.violet_soft),
        ConvertPhase::Quantizing => ("QUANTIZING", pal.accent, pal.accent_soft),
        ConvertPhase::Verifying => ("VERIFYING", pal.violet, pal.violet_soft),
        ConvertPhase::Done => ("DONE", pal.green, pal.green_soft),
        ConvertPhase::Cancelled => ("CANCELLED", pal.amber, pal.amber_soft),
        ConvertPhase::Failed => ("FAILED", pal.red, pal.red_soft),
    }
}

fn draw_convert(app: &mut EnifApp, ui: &mut Ui, h: f32) {
    let pal = p();
    let w = ui.available_width();
    let origin = ui.cursor().min;
    let left_w = ((w - metrics::GAP) * 0.56).floor();
    let left = Rect::from_min_size(origin, vec2(left_w, h));
    let right = Rect::from_min_max(
        pos2(left.right() + metrics::GAP, origin.y),
        pos2(origin.x + w, origin.y + h),
    );

    let has_quantize = app
        .converter_tools
        .as_ref()
        .is_some_and(|t| t.llama_quantize.is_some());
    let has_imatrix = app
        .converter_tools
        .as_ref()
        .is_some_and(|t| t.llama_imatrix.is_some());
    let has_gguf_conv = app
        .converter_tools
        .as_ref()
        .is_some_and(|t| t.gguf_converter.installed);
    let mlx_supported = enif_runtime::is_mlx_supported();
    let has_mlx_conv = app
        .converter_tools
        .as_ref()
        .is_some_and(|t| t.mlx_converter.installed);
    let active = app.has_active_convert();

    let mut trigger_inspect = false;
    let mut trigger_plan = false;
    let mut trigger_start = false;
    let mut trigger_cancel = false;
    let mut go_hardware = false;

    panel_at(ui, left, |ui| {
        panel_header(
            ui,
            "Model converter",
            Some("Re-quantize local GGUF models or convert Safetensors checkpoints"),
            |ui| {
                if button_sm(ui, Btn::Ghost, Some(IconKind::Hardware), "Tools").clicked() {
                    go_hardware = true;
                }
            },
        );
        ui.add_space(10.0);

        // Mode selector.
        if segmented_h(
            ui,
            "convert_mode",
            &mut app.convert_mode,
            &[
                (ConversionKind::QuantizeGguf, "Quantize GGUF"),
                (ConversionKind::SafetensorsToGguf, "Safetensors → GGUF"),
                (ConversionKind::SafetensorsToMlx, "Safetensors → MLX"),
            ],
            metrics::CONTROL_H,
        ) {
            app.convert_plan = None;
            app.convert_plan_error = None;
        }
        ui.add_space(12.0);
        hairline(ui);
        ui.add_space(12.0);

        let form_h = (ui.available_height() - 52.0).max(160.0);
        ScrollArea::vertical()
            .id_salt("convert_form")
            .max_height(form_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 10.0;
                let fw = (ui.available_width() - 8.0).max(200.0);

                // Platform / tool warnings.
                match app.convert_mode {
                    ConversionKind::QuantizeGguf if !has_quantize => {
                        convert_banner(
                            ui,
                            "llama-quantize not installed. Install the llama.cpp runtime under Hardware & Runtime.",
                            pal.amber,
                            pal.amber_soft,
                        );
                    }
                    ConversionKind::SafetensorsToGguf if !has_gguf_conv => {
                        convert_banner(
                            ui,
                            "GGUF Converter Python environment is not installed. Install it under Hardware & Runtime.",
                            pal.amber,
                            pal.amber_soft,
                        );
                    }
                    ConversionKind::SafetensorsToMlx if !mlx_supported => {
                        convert_banner(
                            ui,
                            "Apple Silicon macOS only — MLX conversion is unavailable on this platform.",
                            pal.amber,
                            pal.amber_soft,
                        );
                    }
                    ConversionKind::SafetensorsToMlx if !has_mlx_conv => {
                        convert_banner(
                            ui,
                            "MLX Converter is not installed. Install it under Hardware & Runtime.",
                            pal.amber,
                            pal.amber_soft,
                        );
                    }
                    _ => {}
                }

                match app.convert_mode {
                    ConversionKind::QuantizeGguf => {
                        let gguf_models: Vec<_> = app
                            .local_models
                            .iter()
                            .filter(|m| m.engine == ModelEngine::LlamaCpp && m.variant_of.is_none())
                            .cloned()
                            .collect();
                        ui.label(overline("Source GGUF model"));
                        let selected_label = if app.convert_model_id.is_empty() {
                            "Select a local GGUF model".to_string()
                        } else {
                            short_model_name(&app.convert_model_id).to_string()
                        };
                        dropdown(ui, &selected_label, fw, |ui| {
                            for m in &gguf_models {
                                let meta = format!(
                                    "{} · {}",
                                    m.quant_display(),
                                    format_bytes(m.total_bytes)
                                );
                                if menu_item(
                                    ui,
                                    short_model_name(&m.id),
                                    &meta,
                                    app.convert_model_id == m.id,
                                )
                                .clicked()
                                {
                                    app.convert_model_id = m.id.clone();
                                    app.convert_plan = None;
                                    app.convert_plan_error = None;
                                }
                            }
                        });
                    }
                    ConversionKind::SafetensorsToGguf | ConversionKind::SafetensorsToMlx => {
                        ui.label(overline("Checkpoint source"));
                        segmented_h(
                            ui,
                            "convert_source_kind",
                            &mut app.convert_source_local,
                            &[(false, "Hugging Face"), (true, "Local folder")],
                            metrics::CONTROL_H_SM,
                        );
                        if app.convert_source_local {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                text_field(
                                    ui,
                                    &mut app.convert_local_dir,
                                    "Path to Safetensors directory",
                                    (fw - 110.0).max(160.0),
                                    FieldOpts {
                                        mono: true,
                                        ..Default::default()
                                    },
                                );
                                if button(ui, Btn::Secondary, Some(IconKind::Folder), "Browse…")
                                    .clicked()
                                    && let Some(dir) = rfd::FileDialog::new().pick_folder()
                                {
                                    app.convert_local_dir = dir.display().to_string();
                                }
                            });
                        } else {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                let rev_w = 110.0;
                                let inspect_w = 92.0;
                                let repo_w = (fw - rev_w - inspect_w - 16.0).max(160.0);
                                text_field(
                                    ui,
                                    &mut app.convert_hf_repo,
                                    "org/model-safetensors",
                                    repo_w,
                                    FieldOpts {
                                        mono: true,
                                        ..Default::default()
                                    },
                                );
                                text_field(
                                    ui,
                                    &mut app.convert_hf_revision,
                                    "main",
                                    rev_w,
                                    FieldOpts {
                                        mono: true,
                                        ..Default::default()
                                    },
                                );
                                if button_h(
                                    ui,
                                    Btn::Secondary,
                                    Some(IconKind::Search),
                                    if app.convert_hf_loading {
                                        "Checking…"
                                    } else {
                                        "Inspect"
                                    },
                                    metrics::CONTROL_H,
                                    inspect_w,
                                )
                                .clicked()
                                    && !app.convert_hf_repo.trim().is_empty()
                                {
                                    trigger_inspect = true;
                                }
                            });
                            if let Some(err) = &app.convert_hf_error {
                                ui.label(regular(err, type_scale::CAPTION, pal.red));
                            } else if let Some(info) = &app.convert_hf_info {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    tag(
                                        ui,
                                        &format_bytes(info.total_bytes),
                                        pal.accent,
                                        pal.accent_soft,
                                    );
                                    tag_outline(ui, &format!("{} shards", info.safetensors_count));
                                    tag(
                                        ui,
                                        if info.has_config { "config" } else { "no config" },
                                        if info.has_config {
                                            pal.green
                                        } else {
                                            pal.amber
                                        },
                                        if info.has_config {
                                            pal.green_soft
                                        } else {
                                            pal.amber_soft
                                        },
                                    );
                                    tag(
                                        ui,
                                        if info.has_tokenizer {
                                            "tokenizer"
                                        } else {
                                            "no tokenizer"
                                        },
                                        if info.has_tokenizer {
                                            pal.green
                                        } else {
                                            pal.amber
                                        },
                                        if info.has_tokenizer {
                                            pal.green_soft
                                        } else {
                                            pal.amber_soft
                                        },
                                    );
                                });
                            }
                        }
                    }
                }

                // Mode-specific conversion settings.
                if app.convert_mode == ConversionKind::SafetensorsToGguf {
                    ui.label(overline("Intermediate GGUF type"));
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 12.0;
                        segmented_h(
                            ui,
                            "convert_out_type",
                            &mut app.convert_out_type,
                            &[
                                (SafetensorsOutType::Q8_0, "q8_0"),
                                (SafetensorsOutType::Bf16, "bf16"),
                                (SafetensorsOutType::F16, "f16"),
                                (SafetensorsOutType::F32, "f32"),
                            ],
                            metrics::CONTROL_H_SM,
                        );
                        toggle(ui, &mut app.convert_quantize_after, "Quantize after");
                    });
                }

                if app.convert_mode == ConversionKind::QuantizeGguf
                    || (app.convert_mode == ConversionKind::SafetensorsToGguf
                        && app.convert_quantize_after)
                {
                    ui.label(overline("Quantization recipe"));
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        dropdown(ui, recipe_label(app.convert_recipe), 200.0, |ui| {
                            for recipe in [
                                QuantRecipe::FitServer,
                                QuantRecipe::Standard,
                                QuantRecipe::SmartMoeDynamic,
                            ] {
                                if menu_item(
                                    ui,
                                    recipe_label(recipe),
                                    "",
                                    app.convert_recipe == recipe,
                                )
                                .clicked()
                                {
                                    app.convert_recipe = recipe;
                                }
                            }
                        });
                        if app.convert_recipe != QuantRecipe::FitServer {
                            let cur_quant = app.convert_quant.clone();
                            dropdown(ui, &cur_quant, 130.0, |ui| {
                                for q in SUPPORTED_GGUF_QUANTS {
                                    if menu_item(ui, q, "", app.convert_quant == *q).clicked() {
                                        app.convert_quant = (*q).to_string();
                                    }
                                }
                            });
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        ui.add_enabled_ui(has_imatrix, |ui| {
                            toggle(ui, &mut app.convert_imatrix, "Use importance matrix (imatrix)");
                        });
                        if !has_imatrix {
                            ui.label(regular(
                                "llama-imatrix not installed",
                                type_scale::CAPTION,
                                pal.text_3,
                            ));
                        }
                    });
                    if app.convert_imatrix && has_imatrix {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            text_field(
                                ui,
                                &mut app.convert_calibration_file,
                                "Optional calibration text file (default built-in corpus)",
                                (fw - 110.0).max(160.0),
                                FieldOpts {
                                    mono: true,
                                    height: Some(metrics::CONTROL_H_SM + 2.0),
                                    ..Default::default()
                                },
                            );
                            if button_sm(ui, Btn::Secondary, Some(IconKind::Folder), "Browse…")
                                .clicked()
                                && let Some(file) = rfd::FileDialog::new().pick_file()
                            {
                                app.convert_calibration_file = file.display().to_string();
                            }
                        });
                    }
                }

                if app.convert_mode == ConversionKind::SafetensorsToMlx {
                    ui.label(overline("MLX quantization"));
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 14.0;
                        ui.label(regular("Bits", type_scale::LABEL, pal.text_2));
                        segmented_h(
                            ui,
                            "mlx_bits",
                            &mut app.convert_mlx_bits,
                            &[(2, "2"), (3, "3"), (4, "4"), (6, "6"), (8, "8")],
                            metrics::CONTROL_H_SM,
                        );
                        ui.label(regular("Group size", type_scale::LABEL, pal.text_2));
                        segmented_h(
                            ui,
                            "mlx_group",
                            &mut app.convert_mlx_group_size,
                            &[(32, "32"), (64, "64"), (128, "128")],
                            metrics::CONTROL_H_SM,
                        );
                    });
                }

                ui.label(overline("Output & cleanup"));
                text_field(
                    ui,
                    &mut app.convert_output_name,
                    "Optional output name (auto-generated if empty)",
                    fw,
                    FieldOpts {
                        mono: true,
                        height: Some(metrics::CONTROL_H_SM + 2.0),
                        ..Default::default()
                    },
                );
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 16.0;
                    if app.convert_mode == ConversionKind::QuantizeGguf {
                        toggle(ui, &mut app.convert_allow_requantize, "Allow requantize");
                        toggle(ui, &mut app.convert_delete_source, "Delete source");
                    } else if app.convert_mode == ConversionKind::SafetensorsToGguf {
                        toggle(
                            ui,
                            &mut app.convert_keep_intermediate,
                            "Keep intermediate GGUF",
                        );
                        if !app.convert_source_local {
                            toggle(ui, &mut app.convert_keep_source, "Keep source download");
                        }
                    } else if !app.convert_source_local {
                        toggle(ui, &mut app.convert_keep_source, "Keep source download");
                    }
                });
            });

        // Sticky action bar.
        ui.add_space(10.0);
        hairline(ui);
        ui.add_space(10.0);
        let req_ready = app.build_convert_request().is_some();
        let tool_ready = match app.convert_mode {
            ConversionKind::QuantizeGguf => has_quantize,
            ConversionKind::SafetensorsToGguf => has_gguf_conv,
            ConversionKind::SafetensorsToMlx => mlx_supported && has_mlx_conv,
        };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.add_enabled_ui(req_ready, |ui| {
                if button(
                    ui,
                    Btn::Secondary,
                    Some(IconKind::Activity),
                    "Estimate plan",
                )
                .clicked()
                {
                    trigger_plan = true;
                }
            });
            ui.add_enabled_ui(req_ready && tool_ready && !active, |ui| {
                if button(ui, Btn::Primary, Some(IconKind::Play), "Start conversion").clicked() {
                    trigger_start = true;
                }
            });
            if active && button(ui, Btn::Ghost, Some(IconKind::Stop), "Cancel").clicked() {
                trigger_cancel = true;
            }
        });
    });

    // Right column: Plan card (top) + Job & Logs card (bottom).
    let plan_h = 196.0_f32.min(h * 0.42);
    let plan_rect = Rect::from_min_size(right.min, vec2(right.width(), plan_h));
    let job_rect = Rect::from_min_max(
        pos2(right.left(), plan_rect.bottom() + metrics::GAP),
        right.max,
    );

    panel_at(ui, plan_rect, |ui| {
        panel_header(
            ui,
            "Plan & pre-flight",
            Some("Disk, output size and GPU fit estimate"),
            |_| {},
        );
        ui.add_space(8.0);
        if let Some(err) = &app.convert_plan_error {
            ui.label(regular(err, type_scale::LABEL, pal.red));
        } else if let Some(plan) = &app.convert_plan {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                tag(ui, &plan.recommended_quant, pal.accent, pal.accent_soft);
                tag(
                    ui,
                    plan.estimated_fit.label(),
                    fit_color(plan.estimated_fit),
                    fit_soft(plan.estimated_fit),
                );
                if !plan.disk_space_ok {
                    tag(ui, "LOW DISK", pal.red, pal.red_soft);
                }
            });
            ui.add_space(8.0);
            let disk_txt = plan
                .available_disk_bytes
                .map(format_bytes)
                .unwrap_or_else(|| "Unknown".into());
            for (k, v) in [
                (
                    "Estimated output",
                    format_bytes(plan.estimated_output_bytes),
                ),
                (
                    "Peak scratch disk",
                    format_bytes(plan.estimated_peak_scratch_bytes),
                ),
                ("Free disk space", disk_txt),
            ] {
                ui.horizontal(|ui| {
                    ui.label(regular(k, type_scale::LABEL, pal.text_3));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(v)
                                .font(mono_font(type_scale::LABEL))
                                .color(pal.text),
                        );
                    });
                });
                ui.add_space(3.0);
            }
            if !plan.warnings.is_empty() {
                ui.add_space(4.0);
                for warn in plan.warnings.iter().take(2) {
                    paint_text_fit(
                        ui.painter(),
                        pos2(ui.cursor().left(), ui.cursor().top() + 8.0),
                        Align2::LEFT_CENTER,
                        &format!("⚠ {warn}"),
                        regular_font(type_scale::CAPTION),
                        pal.amber,
                        ui.available_width(),
                    );
                    ui.add_space(16.0);
                }
            }
        } else {
            ui.add_space(14.0);
            empty_state(
                ui,
                IconKind::Activity,
                "No estimate yet",
                "Click “Estimate plan” to check target quant, scratch disk and GPU fit.",
            );
        }
    });

    panel_at(ui, job_rect, |ui| {
        let mut sub = "idle".to_string();
        if let Some(job) = &app.convert_job {
            sub = job.target_label.clone();
        }
        panel_header(ui, "Active job & logs", Some(&sub), |ui| {
            if active && button_sm(ui, Btn::Secondary, Some(IconKind::Stop), "Cancel").clicked() {
                trigger_cancel = true;
            }
        });
        ui.add_space(8.0);
        let Some(job) = &app.convert_job else {
            ui.add_space(28.0);
            empty_state(
                ui,
                IconKind::Zap,
                "No conversion running",
                "Start a conversion on the left to watch live phase progress and logs.",
            );
            return;
        };
        let (lbl, fg, bg) = phase_style(job.phase);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            tag(ui, lbl, fg, bg);
            ui.label(
                RichText::new(format!("{:.0}%", (job.progress * 100.0).clamp(0.0, 100.0)))
                    .font(mono_font(type_scale::LABEL))
                    .color(pal.text),
            );
            ui.label(regular(&job.step_label, type_scale::LABEL, pal.text_2));
        });
        ui.add_space(6.0);
        let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 6.0), Sense::hover());
        paint_progress(
            ui,
            bar,
            Some(job.progress.clamp(0.0, 1.0)),
            fg,
            pal.line_soft,
        );
        if let Some(out) = &job.output_path {
            ui.add_space(6.0);
            let bytes = job
                .output_bytes
                .map(|b| format!(" ({})", format_bytes(b)))
                .unwrap_or_default();
            paint_text_fit(
                ui.painter(),
                pos2(ui.cursor().left(), ui.cursor().top() + 8.0),
                Align2::LEFT_CENTER,
                &format!("Output: {}{bytes}", out.display()),
                mono_font(type_scale::CAPTION),
                pal.green,
                ui.available_width(),
            );
            ui.add_space(16.0);
        }
        if let Some(err) = &job.error {
            ui.add_space(4.0);
            ui.label(regular(err, type_scale::CAPTION, pal.red));
        }
        ui.add_space(8.0);
        let log_h = ui.available_height().max(80.0);
        let log_rect = Rect::from_min_size(ui.cursor().min, vec2(ui.available_width(), log_h));
        ui.painter().rect(
            log_rect,
            CornerRadius::same(6),
            pal.input,
            Stroke::new(1.0, pal.line_soft),
            StrokeKind::Inside,
        );
        let inner = log_rect.shrink(8.0);
        place(ui, inner, Layout::top_down(Align::Min), |ui| {
            ScrollArea::vertical()
                .id_salt("convert_logs")
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if job.logs.is_empty() {
                        ui.label(regular(
                            "Waiting for log output…",
                            type_scale::CAPTION,
                            pal.text_3,
                        ));
                    } else {
                        for line in &job.logs {
                            ui.label(
                                RichText::new(line)
                                    .font(mono_font(type_scale::CAPTION - 0.5))
                                    .color(pal.text_2),
                            );
                        }
                    }
                });
        });
    });

    ui.advance_cursor_after_rect(Rect::from_min_max(origin, pos2(origin.x + w, origin.y + h)));

    if go_hardware {
        app.nav = NavTab::Hardware;
    }
    if trigger_inspect {
        let rev = {
            let trimmed = app.convert_hf_revision.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        };
        app.convert_hf_loading = true;
        app.convert_hf_error = None;
        app.send(BackendCommand::InspectConvertHf {
            repo: app.convert_hf_repo.trim().to_string(),
            revision: rev,
        });
    }
    if trigger_plan && let Some(req) = app.build_convert_request() {
        app.convert_plan_error = None;
        app.send(BackendCommand::PlanConvert(Box::new(req)));
    }
    if trigger_start && let Some(req) = app.build_convert_request() {
        app.send(BackendCommand::StartConvert(Box::new(req)));
    }
    if trigger_cancel {
        app.send(BackendCommand::CancelConvert);
    }
}

fn convert_banner(ui: &mut Ui, text: &str, fg: eframe::egui::Color32, bg: eframe::egui::Color32) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(vec2(w, 34.0), Sense::hover());
    ui.painter().rect(
        rect,
        CornerRadius::same(6),
        bg,
        Stroke::new(1.0, alpha(fg, 0.35)),
        StrokeKind::Inside,
    );
    paint_text_fit(
        ui.painter(),
        pos2(rect.left() + 10.0, rect.center().y),
        Align2::LEFT_CENTER,
        text,
        regular_font(type_scale::CAPTION),
        fg,
        rect.width() - 20.0,
    );
}
