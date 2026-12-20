//! Hardware & Runtime: accelerator telemetry, runtime backend manager and the load preset studio
//! with a live VRAM budget visualizer.

use eframe::egui::{
    Align, Align2, CornerRadius, Layout, Rect, Sense, Stroke, StrokeKind, Ui, pos2, vec2,
};
use enif_core::{
    BackendPreference, KvCacheQuant, LoadPreset, MlxDistributedBackend, MlxDistributedConfig,
    MlxParallelStrategy, ModelEngine, MoeDirectIoMode, MoeOffloadMode, RopeScaling, SplitMode,
    VramEstimate, estimate_model_vram, estimate_vram_fit, format_bytes,
};
use enif_runtime::ConverterToolKind;

use super::{fit_color, fit_soft, short_model_name};
use crate::app::EnifApp;
use crate::backend::BackendCommand;
use crate::theme::{
    alpha, metrics, mono_font, overline, p, regular, regular_font, semibold_font, type_scale,
};
use crate::widgets::{
    Btn, FieldOpts, IconKind, PAGE_HEADER_H, button, dropdown, hairline, menu_item, page_header,
    paint_progress, paint_text_fit, panel_at, panel_header, place, segmented_h, slider,
    stepper_u32, tag, tag_outline, text_field, toggle, vline,
};

const DEVICES_H: f32 = 132.0;
const RUNTIME_H: f32 = 122.0;
const COMPANIONS_H: f32 = 266.0;
const CONVERTER_H: f32 = 178.0;
const PROP_ROW_H: f32 = 36.0;
const BUDGET_H: f32 = 104.0;
const STUDIO_MIN_H: f32 = 560.0;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const BUDGET_SCALE_PAD: f64 = 1.08;

pub fn draw(app: &mut EnifApp, ui: &mut Ui) {
    let hw = &app.hardware;
    let subtitle = format!(
        "{} / {}  ·  {} accelerator{}  ·  recommended backend: {}",
        hw.os,
        hw.arch,
        hw.gpus.len(),
        if hw.gpus.len() == 1 { "" } else { "s" },
        hw.recommended_backend.short_name().to_uppercase()
    );
    page_header(ui, "Hardware & Runtime", &subtitle, |_| {});
    ui.add_space(8.0);

    let w = ui.available_width();
    let origin = ui.cursor().min;
    let dev = Rect::from_min_size(origin, vec2(w, DEVICES_H));
    panel_at(ui, dev, |ui| draw_devices(app, ui));
    let rt = Rect::from_min_size(
        pos2(origin.x, dev.bottom() + metrics::GAP),
        vec2(w, RUNTIME_H),
    );
    panel_at(ui, rt, |ui| draw_runtime(app, ui));
    let comp = Rect::from_min_size(
        pos2(origin.x, rt.bottom() + metrics::GAP),
        vec2(w, COMPANIONS_H),
    );
    panel_at(ui, comp, |ui| draw_companion_engines(app, ui));
    let conv = Rect::from_min_size(
        pos2(origin.x, comp.bottom() + metrics::GAP),
        vec2(w, CONVERTER_H),
    );
    panel_at(ui, conv, |ui| draw_converter_tools(app, ui));
    ui.advance_cursor_after_rect(Rect::from_min_max(
        origin,
        pos2(origin.x + w, conv.bottom()),
    ));
}

pub fn draw_presets(app: &mut EnifApp, ui: &mut Ui) {
    page_header(
        ui,
        "Presets",
        "Default and per-model launch settings, pinned residency, and live VRAM budget",
        |_| {},
    );
    ui.add_space(8.0);

    let w = ui.available_width();
    let origin = ui.cursor().min;
    let used = PAGE_HEADER_H + 8.0 + app.banner_height();
    let studio_h = (app.canvas_size.y - used).max(STUDIO_MIN_H);
    let st = Rect::from_min_size(origin, vec2(w, studio_h));
    panel_at(ui, st, |ui| draw_studio(app, ui));
}

fn draw_devices(app: &EnifApp, ui: &mut Ui) {
    let pal = p();
    let rect = ui.max_rect();
    let n = app.hardware.gpus.len() + 1;
    let gap = 36.0;
    let col_w = (rect.width() - gap * (n as f32 - 1.0)) / n as f32;
    let painter = ui.painter().clone();

    for (i, gpu) in app.hardware.gpus.iter().enumerate() {
        let x = rect.left() + i as f32 * (col_w + gap);
        let c = Rect::from_min_size(pos2(x, rect.top()), vec2(col_w, rect.height()));
        if i > 0 {
            vline(&painter, x - gap / 2.0, c.top() + 4.0, c.bottom() - 4.0);
        }
        let kind = if gpu.is_integrated {
            "INTEGRATED"
        } else if gpu.is_unified_memory {
            "UNIFIED MEMORY"
        } else {
            "DISCRETE"
        };
        painter.text(
            c.left_top() + vec2(0.0, 6.0),
            Align2::LEFT_CENTER,
            format!(
                "GPU {}  ·  {kind}  ·  {}",
                gpu.index,
                gpu.vendor.label().to_uppercase()
            ),
            semibold_font(type_scale::OVERLINE),
            pal.text_3,
        );
        paint_text_fit(
            &painter,
            c.left_top() + vec2(0.0, 28.0),
            Align2::LEFT_CENTER,
            &gpu.name,
            semibold_font(type_scale::TITLE),
            pal.text,
            col_w,
        );
        let ratio = if gpu.vram_total_bytes > 0 {
            gpu.vram_used_bytes as f32 / gpu.vram_total_bytes as f32
        } else {
            0.0
        };
        big_value(
            &painter,
            c.left_top() + vec2(0.0, 58.0),
            &format!("{:.1}", gpu.vram_used_bytes as f64 / GIB),
            &format!("/ {:.1} GiB VRAM", gpu.vram_total_bytes as f64 / GIB),
        );
        painter.text(
            pos2(c.right(), c.top() + 58.0),
            Align2::RIGHT_CENTER,
            format!("{:.0}%", ratio * 100.0),
            semibold_font(type_scale::TITLE),
            meter_color(ratio),
        );
        let bar = Rect::from_min_size(pos2(c.left(), c.top() + 77.0), vec2(col_w, 6.0));
        paint_progress(ui, bar, Some(ratio), meter_color(ratio), pal.line_soft);
        painter.text(
            pos2(c.left(), c.top() + 94.0),
            Align2::LEFT_CENTER,
            format!("{} free", format_bytes(gpu.vram_free_bytes)),
            mono_font(type_scale::CAPTION),
            pal.text_2,
        );
        let summary = gpu_detail_summary(&gpu.details);
        if !summary.is_empty() {
            paint_text_fit(
                &painter,
                pos2(c.right(), c.top() + 94.0),
                Align2::RIGHT_CENTER,
                &summary,
                mono_font(type_scale::CAPTION),
                pal.text_3,
                (col_w - 96.0).max(40.0),
            );
        }
        let tip = gpu_detail_tooltip(&gpu.details);
        if !tip.is_empty() {
            ui.interact(c, ui.scope_id().with(("gpu_card", i)), Sense::hover())
                .on_hover_text(tip);
        }
    }

    // CPU column.
    let hw = &app.hardware;
    let x = rect.left() + (n - 1) as f32 * (col_w + gap);
    let c = Rect::from_min_size(pos2(x, rect.top()), vec2(col_w, rect.height()));
    if n > 1 {
        vline(&painter, x - gap / 2.0, c.top() + 4.0, c.bottom() - 4.0);
    }
    painter.text(
        c.left_top() + vec2(0.0, 6.0),
        Align2::LEFT_CENTER,
        format!(
            "CPU  ·  {} CORES  ·  {} THREADS",
            hw.cpu_physical_cores, hw.cpu_logical_cores
        ),
        semibold_font(type_scale::OVERLINE),
        pal.text_3,
    );
    paint_text_fit(
        &painter,
        c.left_top() + vec2(0.0, 28.0),
        Align2::LEFT_CENTER,
        &hw.cpu_brand,
        semibold_font(type_scale::TITLE),
        pal.text,
        col_w,
    );
    let ram_ratio = if hw.ram_total_bytes > 0 {
        hw.ram_used_bytes as f32 / hw.ram_total_bytes as f32
    } else {
        0.0
    };
    big_value(
        &painter,
        c.left_top() + vec2(0.0, 58.0),
        &format!("{:.1}", hw.ram_used_bytes as f64 / GIB),
        &format!("/ {:.1} GiB RAM", hw.ram_total_bytes as f64 / GIB),
    );
    painter.text(
        pos2(c.right(), c.top() + 58.0),
        Align2::RIGHT_CENTER,
        format!("{:.0}% CPU", hw.cpu_usage_percent),
        semibold_font(type_scale::TITLE),
        pal.text_2,
    );
    let bar = Rect::from_min_size(pos2(c.left(), c.top() + 77.0), vec2(col_w, 6.0));
    paint_progress(
        ui,
        bar,
        Some(ram_ratio),
        meter_color(ram_ratio),
        pal.line_soft,
    );
    painter.text(
        pos2(c.left(), c.top() + 94.0),
        Align2::LEFT_CENTER,
        format!("{} available", format_bytes(hw.ram_available_bytes)),
        mono_font(type_scale::CAPTION),
        pal.text_2,
    );
    let cpu_summary = cpu_detail_summary(&hw.cpu_details);
    if !cpu_summary.is_empty() {
        paint_text_fit(
            &painter,
            pos2(c.right(), c.top() + 94.0),
            Align2::RIGHT_CENTER,
            &cpu_summary,
            mono_font(type_scale::CAPTION),
            pal.text_3,
            (col_w - 110.0).max(40.0),
        );
    }
    let cpu_tip = cpu_detail_tooltip(&hw.cpu_details);
    if !cpu_tip.is_empty() {
        ui.interact(c, ui.scope_id().with("cpu_card"), Sense::hover())
            .on_hover_text(cpu_tip);
    }
}

fn cpu_detail_summary(d: &enif_hw::CpuDetails) -> String {
    let mut parts = Vec::new();
    if let Some(mhz) = d.frequency_mhz {
        parts.push(format!("{:.2} GHz", mhz as f32 / 1000.0));
    }
    if let Some(t) = d.temperature_c {
        parts.push(format!("{t:.0} °C"));
    }
    if let Some(l3) = d.l3_cache_bytes {
        parts.push(format!("L3 {}", format_bytes(l3)));
    }
    parts.join(" · ")
}

fn cpu_detail_tooltip(d: &enif_hw::CpuDetails) -> String {
    let mut lines = Vec::new();
    if let Some(mhz) = d.frequency_mhz {
        if let Some(max) = d.max_frequency_mhz {
            lines.push(format!("Clock: {mhz} / {max} MHz"));
        } else {
            lines.push(format!("Clock: {mhz} MHz"));
        }
    }
    if let Some(t) = d.temperature_c {
        lines.push(format!("Temperature: {t:.0} °C"));
    }
    if let (Some(l2), Some(l3)) = (d.l2_cache_bytes, d.l3_cache_bytes) {
        lines.push(format!(
            "Cache: L2 {} · L3 {}",
            format_bytes(l2),
            format_bytes(l3)
        ));
    } else if let Some(l3) = d.l3_cache_bytes {
        lines.push(format!("L3 cache: {}", format_bytes(l3)));
    } else if let Some(l2) = d.l2_cache_bytes {
        lines.push(format!("L2 cache: {}", format_bytes(l2)));
    }
    if let (Some(s), Some(n)) = (d.sockets, d.numa_nodes) {
        lines.push(format!("Topology: {s} socket(s) · {n} NUMA node(s)"));
    }
    if let (Some(a), Some(b), Some(c)) = (d.load_avg_1m, d.load_avg_5m, d.load_avg_15m) {
        lines.push(format!("Load avg: {a:.2} / {b:.2} / {c:.2}"));
    }
    if !d.features.is_empty() {
        lines.push(format!("Instruction sets: {}", d.features.join(", ")));
    }
    if let Some(os) = &d.os_version {
        lines.push(format!("System: {os}"));
    }
    lines.join("\n")
}

fn meter_color(ratio: f32) -> eframe::egui::Color32 {
    let pal = p();
    if ratio > 0.9 {
        pal.red
    } else if ratio > 0.8 {
        pal.amber
    } else {
        pal.accent
    }
}

fn big_value(
    painter: &eframe::egui::Painter,
    left_center: eframe::egui::Pos2,
    value: &str,
    unit: &str,
) {
    let pal = p();
    let vg = painter.layout_no_wrap(value.to_string(), semibold_font(type_scale::STAT), pal.text);
    let vs = vg.size();
    painter.galley(
        pos2(left_center.x, left_center.y - vs.y / 2.0),
        vg,
        pal.text,
    );
    let ug = painter.layout_no_wrap(
        unit.to_string(),
        regular_font(type_scale::LABEL),
        pal.text_3,
    );
    painter.galley(
        pos2(
            left_center.x + vs.x + 6.0,
            left_center.y + vs.y / 2.0 - ug.size().y - 3.0,
        ),
        ug,
        pal.text_3,
    );
}

fn gpu_detail_summary(d: &enif_hw::GpuDetails) -> String {
    let mut parts = Vec::new();
    if let Some(u) = d.utilization_percent {
        parts.push(format!("{u:.0}% load"));
    }
    if let Some(t) = d.temperature_c {
        parts.push(format!("{t:.0} °C"));
    }
    if let Some(p) = d.power_draw_watts {
        parts.push(format!("{p:.0} W"));
    }
    if parts.len() < 3
        && let (Some(pcie_gen), Some(w)) = (d.pcie_gen, d.pcie_width)
    {
        parts.push(format!("PCIe {pcie_gen}×{w}"));
    }
    parts.join(" · ")
}

fn gpu_detail_tooltip(d: &enif_hw::GpuDetails) -> String {
    let mut lines = Vec::new();
    if let Some(u) = d.utilization_percent {
        lines.push(format!("Load: {u:.0}%"));
    }
    if let Some(t) = d.temperature_c {
        lines.push(format!("Temperature: {t:.0} °C"));
    }
    if let Some(p) = d.power_draw_watts {
        match d.power_limit_watts {
            Some(lim) if lim > 0.0 => lines.push(format!("Power: {p:.0} / {lim:.0} W")),
            _ => lines.push(format!("Power: {p:.0} W")),
        }
    }
    if let Some(f) = d.fan_percent {
        lines.push(format!("Fan: {f:.0}%"));
    }
    if let Some(c) = d.core_clock_mhz {
        match d.core_clock_max_mhz {
            Some(max) if max > 0 => lines.push(format!("Core clock: {c} / {max} MHz")),
            _ => lines.push(format!("Core clock: {c} MHz")),
        }
    }
    if let Some(c) = d.memory_clock_mhz {
        match d.memory_clock_max_mhz {
            Some(max) if max > 0 => lines.push(format!("Memory clock: {c} / {max} MHz")),
            _ => lines.push(format!("Memory clock: {c} MHz")),
        }
    }
    if d.pcie_gen.is_some() || d.pcie_width.is_some() {
        let now = format!(
            "Gen {} ×{}",
            d.pcie_gen.map_or("?".into(), |v| v.to_string()),
            d.pcie_width.map_or("?".into(), |v| v.to_string())
        );
        lines.push(format!("PCIe link: {now}"));
    }
    if let Some(ref s) = d.performance_state {
        lines.push(format!("Performance state: {s}"));
    }
    if let Some(cores) = d.cores {
        lines.push(format!("GPU cores: {cores}"));
    }
    if let Some(ref v) = d.driver_version {
        lines.push(format!("Driver: {v}"));
    }
    if let Some(ref v) = d.firmware_version {
        lines.push(format!("Firmware: {v}"));
    }
    if let Some(ref v) = d.compute_capability {
        lines.push(format!("Compute capability: {v}"));
    }
    if let Some(ref v) = d.pci_bus_id {
        lines.push(format!("PCI bus: {v}"));
    }
    lines.join("\n")
}

fn draw_runtime(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    let rect = ui.max_rect();
    let left_w = (rect.width() * 0.5).min(560.0);
    let left = Rect::from_min_size(rect.min, vec2(left_w, rect.height()));
    let right = Rect::from_min_max(pos2(left.right() + 36.0, rect.top()), rect.max);
    vline(
        ui.painter(),
        left.right() + 18.0,
        rect.top() + 4.0,
        rect.bottom() - 4.0,
    );

    place(ui, left, Layout::top_down(Align::Min), |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.label(
                eframe::egui::RichText::new("Inference runtime")
                    .font(semibold_font(type_scale::TITLE - 1.0))
                    .color(pal.text),
            );
            ui.label(regular("llama.cpp server", type_scale::LABEL, pal.text_3));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if app.runtime_binary.is_some() {
                    tag(ui, "READY", pal.green, pal.green_soft);
                } else {
                    tag(ui, "NOT INSTALLED", pal.amber, pal.amber_soft);
                }
            });
        });
        ui.add_space(12.0);
        ui.label(overline("Accelerator backend"));
        ui.add_space(6.0);
        if segmented_h(
            ui,
            "backend",
            &mut app.config.backend_preference,
            &[
                (BackendPreference::Auto, "Auto"),
                (BackendPreference::Cuda, "CUDA"),
                (BackendPreference::Vulkan, "Vulkan"),
                (BackendPreference::Rocm, "ROCm"),
                (BackendPreference::Metal, "Metal"),
                (BackendPreference::Cpu, "CPU"),
            ],
            metrics::CONTROL_H,
        ) {
            app.save_config();
        }
    });

    place(ui, right, Layout::top_down(Align::Min), |ui| {
        let resolved = app.hardware.resolve_backend(app.config.backend_preference);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(overline("Active binary"));
            if let Some(bin) = &app.runtime_binary {
                ui.add_space(4.0);
                tag(
                    ui,
                    &bin.backend.short_name().to_uppercase(),
                    pal.accent,
                    pal.accent_soft,
                );
                if let Some(ver) = &bin.version {
                    tag_outline(ui, ver);
                }
            }
        });
        ui.add_space(6.0);
        let path_text = app
            .runtime_binary
            .as_ref()
            .map(|b| b.path.display().to_string())
            .unwrap_or_else(|| {
                "Not installed — Enif fetches the official prebuilt binary for your OS and GPU."
                    .into()
            });
        let (pr, _) = ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover());
        paint_text_fit(
            ui.painter(),
            pr.left_center(),
            Align2::LEFT_CENTER,
            &path_text,
            if app.runtime_binary.is_some() {
                mono_font(type_scale::LABEL)
            } else {
                regular_font(type_scale::LABEL)
            },
            if app.runtime_binary.is_some() {
                pal.text
            } else {
                pal.text_2
            },
            pr.width(),
        );
        ui.add_space(10.0);
        if let Some((ModelEngine::LlamaCpp, done, total, msg)) =
            app.runtime_install_progress.clone()
        {
            ui.label(regular(msg, type_scale::LABEL, pal.accent));
            ui.add_space(6.0);
            let frac = (total > 0).then(|| (done as f32 / total as f32).clamp(0.0, 1.0));
            let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 6.0), Sense::hover());
            paint_progress(ui, bar, frac, pal.accent, pal.line_soft);
        } else {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let busy = app.runtime_install_progress.is_some();
                let label = if app.runtime_binary.is_some() {
                    format!("Update {} runtime", resolved.short_name().to_uppercase())
                } else {
                    format!("Install {} runtime", resolved.short_name().to_uppercase())
                };
                if segmented_h(
                    ui,
                    "runtime_channel",
                    &mut app.config.runtime_channel,
                    &[
                        (enif_core::RuntimeChannel::Official, "Official"),
                        (enif_core::RuntimeChannel::EnifFork, "Enif fork"),
                    ],
                    metrics::CONTROL_H_SM,
                ) {
                    app.config.runtime_build = None;
                    app.save_config();
                }
                ui.add_enabled_ui(!busy, |ui| {
                    if button(ui, Btn::Primary, Some(IconKind::Download), &label).clicked() {
                        app.start_auto_install_runtime();
                    }
                });
                if button(ui, Btn::Ghost, Some(IconKind::Folder), "Use custom binary…").clicked()
                    && let Some(path) = rfd::FileDialog::new().pick_file()
                {
                    app.config.custom_llama_server_path = Some(path);
                    app.save_config();
                    app.push_toast("Using custom llama-server binary", false);
                }
            });
        }
    });
}

/// Narrowest engine column that still shows the engine name next to its title.
const ENGINE_SUBTITLE_MIN_WIDTH: f32 = 420.0;

fn draw_companion_engines(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    panel_header(
        ui,
        "Companion engines",
        Some("Shared scheduler for speech-to-text, text-to-speech and image generation"),
        |_| {},
    );
    ui.add_space(10.0);

    let specs = [
        (
            ModelEngine::WhisperCpp,
            "Speech-to-text",
            "whisper.cpp",
            "/v1/audio/transcriptions · /v1/audio/translations",
            true,
        ),
        (
            ModelEngine::StableDiffusionCpp,
            "Image generation",
            "stable-diffusion.cpp",
            "/v1/images/generations · /v1/images/edits",
            true,
        ),
        (
            ModelEngine::Onnx,
            "Speech & audio (ONNX)",
            "ONNX Runtime",
            "/v1/audio/speech · /v1/audio/transcriptions",
            true,
        ),
        (
            ModelEngine::Mlx,
            "Apple Silicon MLX",
            "mlx_lm.server",
            "/v1/chat/completions · /v1/completions",
            enif_runtime::is_mlx_supported(),
        ),
    ];

    let area = ui.available_rect_before_wrap();
    let col_gap = 36.0;
    let row_gap = 18.0;
    let col_w = (area.width() - col_gap) / 2.0;
    let row_h = (area.height() - row_gap) / 2.0;
    vline(
        ui.painter(),
        area.left() + col_w + col_gap / 2.0,
        area.top() + 2.0,
        area.bottom() - 2.0,
    );
    ui.painter().line_segment(
        [
            pos2(area.left(), area.top() + row_h + row_gap / 2.0),
            pos2(area.right(), area.top() + row_h + row_gap / 2.0),
        ],
        Stroke::new(1.0, pal.line_soft),
    );

    for (idx, (engine, title, sub, routes, supported)) in specs.into_iter().enumerate() {
        let col = idx % 2;
        let row = idx / 2;
        let x = area.left() + col as f32 * (col_w + col_gap);
        let y = area.top() + row as f32 * (row_h + row_gap);
        let col_rect = Rect::from_min_size(pos2(x, y), vec2(col_w, row_h));
        let installed = app.runtime_for(engine).cloned();
        let installing_this = app
            .runtime_install_progress
            .as_ref()
            .filter(|(e, _, _, _)| *e == engine)
            .cloned();
        let any_installing = app.runtime_install_progress.is_some();

        place(ui, col_rect, Layout::top_down(Align::Min), |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(
                    eframe::egui::RichText::new(title)
                        .font(semibold_font(type_scale::BODY))
                        .color(pal.text),
                );
                // Narrow columns show the engine in the detail line and buttons instead.
                if col_w >= ENGINE_SUBTITLE_MIN_WIDTH {
                    ui.label(regular(sub, type_scale::LABEL, pal.text_3));
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if let Some(bin) = &installed {
                        tag(ui, "READY", pal.green, pal.green_soft);
                        if let Some(ver) = &bin.version {
                            tag_outline(ui, ver);
                        }
                        let backend_badge = if engine == ModelEngine::Onnx
                            && bin.backend == BackendPreference::Metal
                        {
                            "COREML".to_string()
                        } else {
                            bin.backend.short_name().to_uppercase()
                        };
                        tag(ui, &backend_badge, pal.accent, pal.accent_soft);
                    } else if !supported {
                        tag_outline(ui, "Apple Silicon macOS only");
                    } else {
                        tag(ui, "NOT INSTALLED", pal.amber, pal.amber_soft);
                    }
                });
            });
            ui.add_space(4.0);
            let detail = installed
                .as_ref()
                .map(|b| {
                    b.library_path
                        .as_deref()
                        .unwrap_or(b.path.as_path())
                        .display()
                        .to_string()
                })
                .unwrap_or_else(|| {
                    if !supported {
                        "MLX runtime requires macOS on Apple Silicon (arm64)".to_string()
                    } else {
                        routes.to_string()
                    }
                });
            let (pr, _) = ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover());
            paint_text_fit(
                ui.painter(),
                pr.left_center(),
                Align2::LEFT_CENTER,
                &detail,
                if installed.is_some() {
                    mono_font(type_scale::CAPTION)
                } else {
                    regular_font(type_scale::CAPTION)
                },
                if installed.is_some() {
                    pal.text_2
                } else {
                    pal.text_3
                },
                pr.width(),
            );
            ui.add_space(8.0);
            if let Some((_, done, total, msg)) = installing_this {
                ui.label(regular(msg, type_scale::CAPTION, pal.accent));
                ui.add_space(4.0);
                let frac = (total > 0).then(|| (done as f32 / total as f32).clamp(0.0, 1.0));
                let (bar, _) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 6.0), Sense::hover());
                paint_progress(ui, bar, frac, pal.accent, pal.line_soft);
            } else {
                ui.push_id(engine.label(), |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let btn_label = if installed.is_some() {
                            format!("Update {sub}")
                        } else {
                            format!("Install {sub}")
                        };
                        ui.add_enabled_ui(supported && !any_installing, |ui| {
                            if button(
                                ui,
                                if installed.is_some() {
                                    Btn::Secondary
                                } else {
                                    Btn::Primary
                                },
                                Some(IconKind::Download),
                                &btn_label,
                            )
                            .clicked()
                            {
                                app.start_auto_install_engine(engine);
                            }
                            if let Some(bin) = installed
                                .as_ref()
                                .filter(|b| b.source == enif_runtime::RuntimeSource::Managed)
                                && button(ui, Btn::Ghost, Some(IconKind::Refresh), "Rollback")
                                    .clicked()
                            {
                                app.send(crate::backend::BackendCommand::RollbackRuntime {
                                    engine,
                                    backend: bin.backend,
                                });
                            }
                        });
                        let custom_lbl = if engine == ModelEngine::Onnx {
                            "Custom library…"
                        } else {
                            "Custom binary…"
                        };
                        if supported
                            && button(ui, Btn::Ghost, Some(IconKind::Folder), custom_lbl).clicked()
                            && let Some(path) = rfd::FileDialog::new().pick_file()
                        {
                            match engine {
                                ModelEngine::WhisperCpp => {
                                    app.config.custom_whisper_server_path = Some(path);
                                    app.push_toast("Using custom whisper-server binary", false);
                                }
                                ModelEngine::StableDiffusionCpp => {
                                    app.config.custom_sd_server_path = Some(path);
                                    app.push_toast("Using custom sd-server binary", false);
                                }
                                ModelEngine::Onnx => {
                                    app.config.custom_onnx_runtime_path = Some(path);
                                    app.push_toast("Using custom ONNX Runtime library", false);
                                }
                                ModelEngine::Mlx => {
                                    app.config.custom_mlx_python_path = Some(path);
                                    app.push_toast("Using custom MLX Python binary", false);
                                }
                                ModelEngine::LlamaCpp => {}
                            }
                            app.save_config();
                        }
                    });
                });
            }
        });
    }
}

fn draw_converter_tools(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    panel_header(
        ui,
        "Conversion & quantization tools",
        Some("Local GGUF re-quantization, importance matrices, and Safetensors converters"),
        |_| {},
    );
    ui.add_space(10.0);

    let area = ui.available_rect_before_wrap();
    let col_gap = 36.0;
    let col_w = (area.width() - col_gap) / 2.0;
    let left = Rect::from_min_size(area.min, vec2(col_w, area.height()));
    let right = Rect::from_min_max(pos2(left.right() + col_gap, area.top()), area.max);
    vline(
        ui.painter(),
        left.right() + col_gap / 2.0,
        area.top() + 2.0,
        area.bottom() - 2.0,
    );

    let tools = app.converter_tools.clone();
    let install = app.converter_install.clone();
    let installing_busy = install.active;
    let mut trigger_install: Option<ConverterToolKind> = None;

    place(ui, left, Layout::top_down(Align::Min), |ui| {
        ui.label(overline("llama.cpp binaries"));
        ui.add_space(6.0);
        for (name, path) in [
            (
                "llama-quantize",
                tools.as_ref().and_then(|t| t.llama_quantize.as_deref()),
            ),
            (
                "llama-imatrix",
                tools.as_ref().and_then(|t| t.llama_imatrix.as_deref()),
            ),
        ] {
            ui.horizontal(|ui| {
                ui.label(
                    eframe::egui::RichText::new(name)
                        .font(mono_font(type_scale::LABEL))
                        .color(pal.text),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if path.is_some() {
                        tag(ui, "READY", pal.green, pal.green_soft);
                    } else {
                        tag(ui, "NOT FOUND", pal.amber, pal.amber_soft);
                    }
                });
            });
            let detail = path
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "Bundled with llama.cpp runtime install".to_string());
            let (pr, _) = ui.allocate_exact_size(vec2(ui.available_width(), 16.0), Sense::hover());
            paint_text_fit(
                ui.painter(),
                pr.left_center(),
                Align2::LEFT_CENTER,
                &detail,
                mono_font(type_scale::CAPTION - 0.5),
                if path.is_some() {
                    pal.text_2
                } else {
                    pal.text_3
                },
                pr.width(),
            );
            ui.add_space(6.0);
        }
    });

    place(ui, right, Layout::top_down(Align::Min), |ui| {
        let gguf_status = tools.as_ref().map(|t| &t.gguf_converter);
        let mlx_status = tools.as_ref().map(|t| &t.mlx_converter);
        let mlx_supported = enif_runtime::is_mlx_supported();

        // GGUF Converter row.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(
                eframe::egui::RichText::new("GGUF Converter")
                    .font(semibold_font(type_scale::BODY))
                    .color(pal.text),
            );
            if let Some(st) = gguf_status
                && st.installed
            {
                tag(ui, "READY", pal.green, pal.green_soft);
                if let Some(ver) = &st.version {
                    tag_outline(ui, ver);
                }
            } else {
                tag(ui, "NOT INSTALLED", pal.amber, pal.amber_soft);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let lbl = if gguf_status.is_some_and(|s| s.installed) {
                    "Reinstall"
                } else {
                    "Install"
                };
                ui.add_enabled_ui(!installing_busy, |ui| {
                    if button(ui, Btn::Secondary, Some(IconKind::Download), lbl).clicked() {
                        trigger_install = Some(ConverterToolKind::GgufConverter);
                    }
                });
            });
        });
        ui.add_space(8.0);

        // MLX Converter row.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(
                eframe::egui::RichText::new("MLX Converter")
                    .font(semibold_font(type_scale::BODY))
                    .color(pal.text),
            );
            if !mlx_supported {
                tag_outline(ui, "Apple Silicon macOS only");
            } else if let Some(st) = mlx_status
                && st.installed
            {
                tag(ui, "READY", pal.green, pal.green_soft);
                if let Some(ver) = &st.version {
                    tag_outline(ui, ver);
                }
            } else {
                tag(ui, "NOT INSTALLED", pal.amber, pal.amber_soft);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if mlx_supported {
                    let lbl = if mlx_status.is_some_and(|s| s.installed) {
                        "Reinstall"
                    } else {
                        "Install"
                    };
                    ui.add_enabled_ui(!installing_busy, |ui| {
                        if button(ui, Btn::Secondary, Some(IconKind::Download), lbl).clicked() {
                            trigger_install = Some(ConverterToolKind::MlxConverter);
                        }
                    });
                }
            });
        });

        if install.active {
            ui.add_space(10.0);
            ui.label(regular(&install.message, type_scale::CAPTION, pal.accent));
            ui.add_space(4.0);
            let frac = (install.total > 0)
                .then(|| (install.downloaded as f32 / install.total as f32).clamp(0.0, 1.0));
            let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 6.0), Sense::hover());
            paint_progress(ui, bar, frac, pal.accent, pal.line_soft);
        } else if let Some(err) = &install.error {
            ui.add_space(8.0);
            ui.label(regular(err, type_scale::CAPTION, pal.red));
        } else if !install.message.is_empty() {
            ui.add_space(8.0);
            ui.label(regular(&install.message, type_scale::CAPTION, pal.text_3));
        }
    });

    if let Some(kind) = trigger_install {
        app.send(BackendCommand::InstallConverterTool(kind));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Preset studio
// ─────────────────────────────────────────────────────────────────────────────

fn draw_studio(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    let target_label = app
        .selected_preset_target
        .as_deref()
        .map(short_model_name)
        .unwrap_or("Global default preset")
        .to_string();
    let mut pick: Option<Option<String>> = None;
    let mut save = false;
    let mut reset = false;
    let models: Vec<(String, bool)> = app
        .local_models
        .iter()
        .map(|m| (m.id.clone(), app.config.model_presets.contains_key(&m.id)))
        .collect();
    let current = app.selected_preset_target.clone();
    let header_engine = current
        .as_ref()
        .and_then(|id| app.local_models.iter().find(|m| &m.id == id))
        .map_or(ModelEngine::LlamaCpp, |m| m.engine);
    let studio_subtitle = match header_engine {
        ModelEngine::WhisperCpp => "whisper-server launch parameters",
        ModelEngine::StableDiffusionCpp => "sd-server launch parameters",
        ModelEngine::LlamaCpp => "llama-server launch parameters",
        ModelEngine::Onnx => "ONNX speech engine parameters",
        ModelEngine::Mlx => "MLX server launch parameters",
    };
    panel_header(ui, "Load preset studio", Some(studio_subtitle), |ui| {
        if button(ui, Btn::Primary, Some(IconKind::Check), "Save preset").clicked() {
            save = true;
        }
        if button(ui, Btn::Ghost, Some(IconKind::Refresh), "Reset").clicked() {
            reset = true;
        }
        ui.add_space(6.0);
        dropdown(ui, &target_label, 300.0, |ui| {
            if menu_item(ui, "Global default preset", "", current.is_none()).clicked() {
                pick = Some(None);
            }
            for (id, custom) in &models {
                if menu_item(
                    ui,
                    short_model_name(id),
                    if *custom { "custom" } else { "" },
                    current.as_deref() == Some(id.as_str()),
                )
                .clicked()
                {
                    pick = Some(Some(id.clone()));
                }
            }
        });
        ui.label(regular("Applies to", type_scale::LABEL, pal.text_3));
    });
    if let Some(t) = pick {
        app.selected_preset_target = t;
    }
    if save {
        app.save_config();
        app.push_toast("Saved load preset", false);
    }
    if reset {
        if let Some(id) = &app.selected_preset_target {
            app.config.model_presets.remove(id);
        } else {
            app.config.default_preset = LoadPreset::default();
        }
        app.save_config();
    }
    ui.add_space(10.0);

    let target_model = app
        .selected_preset_target
        .as_ref()
        .and_then(|id| app.local_models.iter().find(|m| &m.id == id))
        .cloned();
    let max_layers = target_model
        .as_ref()
        .and_then(|m| m.block_count())
        .unwrap_or(80);
    let max_moe_layers = target_model
        .as_ref()
        .and_then(|m| m.metadata.as_ref())
        .map(|m| m.moe_layer_count())
        .filter(|&n| n > 0)
        .unwrap_or(max_layers);
    let physical = app.hardware.cpu_physical_cores.max(1) as u32;
    let total_vram_for_auto = app.hardware.total_vram_bytes();
    let total_ram_for_auto = app.hardware.ram_total_bytes;
    let auto_cache_preview = target_model.as_ref().and_then(|m| {
        let preview_preset = app.config.preset_for(&m.id);
        let est = estimate_vram_fit(
            m.total_bytes,
            m.metadata.as_ref(),
            &preview_preset,
            total_vram_for_auto,
            total_ram_for_auto,
        );
        est.moe_plan.map(|p| (p.action, p.cache_mib))
    });
    let target_engine = target_model
        .as_ref()
        .map_or(ModelEngine::LlamaCpp, |m| m.engine);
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

    if target_engine == ModelEngine::WhisperCpp {
        let mut ready = preset.keep_loaded && preset.load_on_startup;
        if toggle(
            ui,
            &mut ready,
            "Always ready · start and pin this speech model",
        )
        .changed()
        {
            preset.keep_loaded = ready;
            preset.load_on_startup = ready;
        }
    }
    type RowFn<'a> = Box<dyn FnOnce(&mut Ui, &mut LoadPreset) + 'a>;
    type Rows<'a> = Vec<(&'static str, RowFn<'a>)>;
    let (left_rows, right_rows): (Rows, Rows) = match target_engine {
        ModelEngine::WhisperCpp => (
            vec![
                (
                    "Residency",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        ui.spacing_mut().item_spacing.x = 16.0;
                        toggle(ui, &mut preset.keep_loaded, "Keep loaded (pin)");
                        toggle(ui, &mut preset.load_on_startup, "Load on startup");
                    }),
                ),
                (
                    "GPU offload",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut use_gpu = preset.gpu_layers != Some(0);
                        if toggle(ui, &mut use_gpu, "Use GPU acceleration").changed() {
                            preset.gpu_layers = if use_gpu { None } else { Some(0) };
                        }
                    }),
                ),
                (
                    "Flash attention",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        toggle(
                            ui,
                            &mut preset.flash_attention,
                            "Faster attention, lower memory (-fa)",
                        );
                    }),
                ),
            ],
            vec![
                (
                    "Default language",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut lang = preset.whisper_language.clone().unwrap_or_default();
                        if text_field(
                            ui,
                            &mut lang,
                            "auto (or en, de, ja)",
                            150.0,
                            FieldOpts {
                                mono: true,
                                height: Some(metrics::CONTROL_H_SM + 2.0),
                                ..Default::default()
                            },
                        )
                        .changed()
                        {
                            let t = lang.trim();
                            preset.whisper_language = (!t.is_empty()).then(|| t.to_string());
                        }
                    }),
                ),
                (
                    "CPU threads",
                    Box::new(move |ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut auto = preset.threads.is_none();
                        if toggle(ui, &mut auto, "Auto").changed() {
                            preset.threads = if auto { None } else { Some(physical) };
                        }
                        if let Some(t) = preset.threads.as_mut() {
                            stepper_u32(ui, "threads", t, (1, 256), 1, "", 104.0);
                        } else {
                            ui.label(
                                eframe::egui::RichText::new(format!("{physical} physical cores"))
                                    .font(regular_font(type_scale::LABEL))
                                    .color(pal.text_3),
                            );
                        }
                    }),
                ),
                (
                    "Extra CLI args",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut joined = preset.extra_args.join(" ");
                        if text_field(
                            ui,
                            &mut joined,
                            "--vad",
                            (ui.available_width() - 8.0).max(120.0),
                            FieldOpts {
                                mono: true,
                                height: Some(metrics::CONTROL_H_SM + 2.0),
                                ..Default::default()
                            },
                        )
                        .changed()
                        {
                            preset.extra_args =
                                joined.split_whitespace().map(ToString::to_string).collect();
                        }
                    }),
                ),
            ],
        ),
        ModelEngine::Onnx => {
            let prefers_gpu = target_model
                .as_ref()
                .and_then(|m| m.onnx.as_ref())
                .is_some_and(enif_core::OnnxSpeechModel::prefers_gpu);
            let mut left: Rows = vec![(
                "Residency",
                Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                    ui.spacing_mut().item_spacing.x = 16.0;
                    toggle(ui, &mut preset.keep_loaded, "Keep loaded (pin)");
                    toggle(ui, &mut preset.load_on_startup, "Load on startup");
                }),
            )];
            if prefers_gpu {
                left.push((
                    "GPU offload",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut use_gpu = preset.gpu_layers != Some(0);
                        if toggle(ui, &mut use_gpu, "Use GPU acceleration").changed() {
                            preset.gpu_layers = if use_gpu { None } else { Some(0) };
                        }
                    }),
                ));
            }
            (
                left,
                vec![
                    (
                        "CPU threads",
                        Box::new(move |ui: &mut Ui, preset: &mut LoadPreset| {
                            let mut auto = preset.threads.is_none();
                            if toggle(ui, &mut auto, "Auto").changed() {
                                preset.threads = if auto {
                                    None
                                } else {
                                    Some(enif_core::config::ONNX_DEFAULT_THREADS)
                                };
                            }
                            if let Some(t) = preset.threads.as_mut() {
                                stepper_u32(ui, "threads", t, (1, 64), 1, "", 104.0);
                            } else {
                                ui.label(
                                    eframe::egui::RichText::new(format!(
                                        "{} per request",
                                        enif_core::config::ONNX_DEFAULT_THREADS
                                    ))
                                    .font(regular_font(type_scale::LABEL))
                                    .color(pal.text_3),
                                );
                            }
                        }),
                    ),
                    (
                        "Parallel requests",
                        Box::new(move |ui: &mut Ui, preset: &mut LoadPreset| {
                            let mut auto = preset.parallel_slots.is_none();
                            if toggle(ui, &mut auto, "Auto").changed() {
                                preset.parallel_slots = if auto {
                                    None
                                } else {
                                    Some(enif_core::config::ONNX_DEFAULT_PARALLEL)
                                };
                            }
                            if let Some(n) = preset.parallel_slots.as_mut() {
                                stepper_u32(ui, "parallel", n, (1, 16), 1, "", 104.0);
                            } else {
                                ui.label(
                                    eframe::egui::RichText::new(format!(
                                        "{} at once",
                                        enif_core::config::ONNX_DEFAULT_PARALLEL
                                    ))
                                    .font(regular_font(type_scale::LABEL))
                                    .color(pal.text_3),
                                );
                            }
                        }),
                    ),
                ],
            )
        }
        ModelEngine::StableDiffusionCpp => (
            vec![
                (
                    "Residency",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        ui.spacing_mut().item_spacing.x = 16.0;
                        toggle(ui, &mut preset.keep_loaded, "Keep loaded (pin)");
                        toggle(ui, &mut preset.load_on_startup, "Load on startup");
                    }),
                ),
                (
                    "CPU offload",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        toggle(
                            ui,
                            &mut preset.sd_offload_to_cpu,
                            "Offload text encoders to RAM between steps",
                        );
                    }),
                ),
                (
                    "VAE tiling",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        toggle(
                            ui,
                            &mut preset.sd_vae_tiling,
                            "Lower peak VRAM at high resolutions",
                        );
                    }),
                ),
                (
                    "Flash attention",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        toggle(
                            ui,
                            &mut preset.flash_attention,
                            "Diffusion flash attention (--diffusion-fa)",
                        );
                    }),
                ),
            ],
            vec![
                (
                    "Default steps",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut auto = preset.sd_steps.is_none();
                        if toggle(ui, &mut auto, "Auto").changed() {
                            preset.sd_steps = if auto { None } else { Some(20) };
                        }
                        if let Some(steps) = preset.sd_steps.as_mut() {
                            stepper_u32(ui, "sd_steps", steps, (1, 150), 1, "", 104.0);
                        }
                    }),
                ),
                (
                    "Default CFG scale",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut cfg_txt = preset
                            .sd_cfg_scale
                            .map(|v| format!("{v:.1}"))
                            .unwrap_or_default();
                        if text_field(
                            ui,
                            &mut cfg_txt,
                            "auto",
                            104.0,
                            FieldOpts {
                                mono: true,
                                height: Some(metrics::CONTROL_H_SM + 2.0),
                                ..Default::default()
                            },
                        )
                        .changed()
                        {
                            let t = cfg_txt.trim();
                            preset.sd_cfg_scale = if t.is_empty() {
                                None
                            } else {
                                t.parse::<f32>().ok().filter(|v| *v > 0.0)
                            };
                        }
                    }),
                ),
                (
                    "CPU threads",
                    Box::new(move |ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut auto = preset.threads.is_none();
                        if toggle(ui, &mut auto, "Auto").changed() {
                            preset.threads = if auto { None } else { Some(physical) };
                        }
                        if let Some(t) = preset.threads.as_mut() {
                            stepper_u32(ui, "threads", t, (1, 256), 1, "", 104.0);
                        } else {
                            ui.label(
                                eframe::egui::RichText::new(format!("{physical} physical cores"))
                                    .font(regular_font(type_scale::LABEL))
                                    .color(pal.text_3),
                            );
                        }
                    }),
                ),
                (
                    "Extra CLI args",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut joined = preset.extra_args.join(" ");
                        if text_field(
                            ui,
                            &mut joined,
                            "--sampling-method euler",
                            (ui.available_width() - 8.0).max(120.0),
                            FieldOpts {
                                mono: true,
                                height: Some(metrics::CONTROL_H_SM + 2.0),
                                ..Default::default()
                            },
                        )
                        .changed()
                        {
                            preset.extra_args =
                                joined.split_whitespace().map(ToString::to_string).collect();
                        }
                    }),
                ),
            ],
        ),
        ModelEngine::LlamaCpp | ModelEngine::Mlx => {
            let kv_opts = [
                (KvCacheQuant::F16, "f16"),
                (KvCacheQuant::Q8_0, "q8_0"),
                (KvCacheQuant::Q4_0, "q4_0"),
            ];
            let left_rows: Vec<(&str, RowFn)> = vec![
                (
                    "GPU offload",
                    Box::new(move |ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut all = preset.gpu_layers.is_none();
                        if toggle(ui, &mut all, "All").changed() {
                            preset.gpu_layers = if all { None } else { Some(max_layers) };
                        }
                        ui.add_enabled_ui(!all, |ui| {
                            let mut v = f64::from(preset.gpu_layers.unwrap_or(max_layers));
                            if slider(
                                ui,
                                "ngl",
                                &mut v,
                                0.0,
                                f64::from(max_layers),
                                1.0,
                                (ui.available_width() - 70.0).max(80.0),
                            ) {
                                preset.gpu_layers = Some(v as u32);
                            }
                        });
                        ui.label(
                            eframe::egui::RichText::new(format!(
                                "{} / {max_layers}",
                                preset.gpu_layers.unwrap_or(max_layers)
                            ))
                            .font(mono_font(type_scale::LABEL))
                            .color(pal.text_2),
                        );
                    }),
                ),
                (
                    "Context length",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        segmented_h(
                            ui,
                            "ctx",
                            &mut preset.context_length,
                            &[(4096, "4K"), (8192, "8K"), (16384, "16K"), (32768, "32K")],
                            metrics::CONTROL_H_SM,
                        );
                        stepper_u32(
                            ui,
                            "ctx_n",
                            &mut preset.context_length,
                            (512, 262_144),
                            512,
                            "",
                            112.0,
                        );
                    }),
                ),
                (
                    "Flash attention",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        toggle(
                            ui,
                            &mut preset.flash_attention,
                            "Faster attention, lower memory (-fa)",
                        );
                    }),
                ),
                (
                    "Batch / micro-batch",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        stepper_u32(
                            ui,
                            "batch",
                            &mut preset.batch_size,
                            (64, 16384),
                            64,
                            "b ",
                            112.0,
                        );
                        stepper_u32(
                            ui,
                            "ubatch",
                            &mut preset.ubatch_size,
                            (32, 8192),
                            32,
                            "ub ",
                            112.0,
                        );
                    }),
                ),
                (
                    "Memory",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        toggle(ui, &mut preset.mmap, "mmap");
                        toggle(ui, &mut preset.mlock, "mlock");
                        toggle(ui, &mut preset.embeddings, "Embed");
                        toggle(ui, &mut preset.reranking, "Rerank");
                    }),
                ),
                (
                    "MoE offload",
                    Box::new(move |ui: &mut Ui, preset: &mut LoadPreset| {
                        if segmented_h(
                            ui,
                            "moe_offload",
                            &mut preset.moe_offload,
                            &[
                                (MoeOffloadMode::Auto, "Auto"),
                                (MoeOffloadMode::Off, "Off"),
                                (MoeOffloadMode::AllCpu, "All CPU"),
                                (MoeOffloadMode::FirstNLayers, "First N"),
                            ],
                            metrics::CONTROL_H_SM,
                        ) && preset.moe_offload == MoeOffloadMode::FirstNLayers
                            && preset.moe_cpu_layers.is_none()
                        {
                            preset.moe_cpu_layers = Some(max_moe_layers);
                        }
                        if preset.moe_offload == MoeOffloadMode::FirstNLayers {
                            let n = preset.moe_cpu_layers.get_or_insert(max_moe_layers);
                            stepper_u32(
                                ui,
                                "moe_cpu_layers",
                                n,
                                (1, max_moe_layers.max(1)),
                                1,
                                "L ",
                                90.0,
                            );
                        }
                    }),
                ),
                (
                    "MoE CPU share",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut auto = preset.moe_cache_cpu_share.is_none();
                        if toggle(ui, &mut auto, "Auto").changed() {
                            preset.moe_cache_cpu_share = if auto { None } else { Some(0.95) };
                        }
                        if let Some(share) = preset.moe_cache_cpu_share.as_mut() {
                            let mut pct = f64::from((*share * 100.0).round());
                            if slider(
                                ui,
                                "moe_cpu_share",
                                &mut pct,
                                0.0,
                                100.0,
                                5.0,
                                (ui.available_width() - 56.0).max(64.0),
                            ) {
                                *share = (pct as f32 / 100.0).clamp(0.0, 1.0);
                            }
                            ui.label(
                                eframe::egui::RichText::new(format!("{:.0}%", pct))
                                    .font(mono_font(type_scale::LABEL))
                                    .color(pal.text_2),
                            );
                        } else {
                            ui.label(
                                eframe::egui::RichText::new(
                                    "auto (95% discrete Vulkan/ROCm, 0% CUDA/Metal)",
                                )
                                .font(regular_font(type_scale::LABEL))
                                .color(pal.text_3),
                            );
                        }
                    }),
                ),
                (
                    "MoE hot-expert pin",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut on = preset.moe_pin_mib.unwrap_or(0) > 0;
                        if toggle(ui, &mut on, "Pin").changed() {
                            preset.moe_pin_mib = if on { Some(4096) } else { None };
                        }
                        if let Some(mib) = preset.moe_pin_mib.as_mut().filter(|m| **m > 0) {
                            stepper_u32(ui, "moe_pin_mib", mib, (256, 65536), 256, "", 104.0);
                            ui.label(
                                eframe::egui::RichText::new("MiB")
                                    .font(regular_font(type_scale::LABEL))
                                    .color(pal.text_3),
                            );
                        }
                        let mut record =
                            preset.moe_expert_stats || preset.moe_pin_mib.unwrap_or(0) > 0;
                        if toggle(ui, &mut record, "Profile").changed() {
                            preset.moe_expert_stats = record;
                        }
                    }),
                ),
            ];
            let right_rows: Vec<(&str, RowFn)> = vec![
                (
                    "KV cache  K / V",
                    Box::new(move |ui: &mut Ui, preset: &mut LoadPreset| {
                        segmented_h(
                            ui,
                            "kvk",
                            &mut preset.kv_cache_k,
                            &kv_opts,
                            metrics::CONTROL_H_SM,
                        );
                        segmented_h(
                            ui,
                            "kvv",
                            &mut preset.kv_cache_v,
                            &kv_opts,
                            metrics::CONTROL_H_SM,
                        );
                    }),
                ),
                (
                    "CPU threads",
                    Box::new(move |ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut auto = preset.threads.is_none();
                        if toggle(ui, &mut auto, "Auto").changed() {
                            preset.threads = if auto { None } else { Some(physical) };
                        }
                        if let Some(t) = preset.threads.as_mut() {
                            stepper_u32(ui, "threads", t, (1, 256), 1, "", 104.0);
                        } else {
                            ui.label(
                                eframe::egui::RichText::new(format!("{physical} physical cores"))
                                    .font(regular_font(type_scale::LABEL))
                                    .color(pal.text_3),
                            );
                        }
                    }),
                ),
                (
                    "RoPE scaling",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        segmented_h(
                            ui,
                            "rope",
                            &mut preset.rope_scaling,
                            &[
                                (RopeScaling::None, "Model default"),
                                (RopeScaling::Linear, "Linear"),
                                (RopeScaling::Yarn, "YaRN"),
                            ],
                            metrics::CONTROL_H_SM,
                        );
                    }),
                ),
                (
                    "Multi-GPU split",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        segmented_h(
                            ui,
                            "split",
                            &mut preset.split_mode,
                            &[
                                (SplitMode::Layer, "Layer"),
                                (SplitMode::Row, "Row"),
                                (SplitMode::None, "Single"),
                            ],
                            metrics::CONTROL_H_SM,
                        );
                        let ts = preset.tensor_split.get_or_insert_with(String::new);
                        text_field(
                            ui,
                            ts,
                            "50,50",
                            92.0,
                            FieldOpts {
                                mono: true,
                                height: Some(metrics::CONTROL_H_SM + 2.0),
                                ..Default::default()
                            },
                        );
                    }),
                ),
                (
                    "Parallel slots",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut auto = preset.parallel_slots.is_none();
                        if toggle(ui, &mut auto, "Auto").changed() {
                            preset.parallel_slots = if auto { None } else { Some(1) };
                        }
                        if let Some(slots) = preset.parallel_slots.as_mut() {
                            stepper_u32(ui, "parallel", slots, (1, 16), 1, "", 104.0);
                        }
                        ui.label(
                            eframe::egui::RichText::new(if preset.parallel_slots.is_none() {
                                "llama.cpp decides (shared KV cache)"
                            } else {
                                "concurrent requests per model"
                            })
                            .font(regular_font(type_scale::LABEL))
                            .color(pal.text_3),
                        );
                    }),
                ),
                (
                    "MoE VRAM cache",
                    Box::new(move |ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut auto = preset.moe_cache_mib.is_none();
                        if toggle(ui, &mut auto, "Auto").changed() {
                            preset.moe_cache_mib = if auto {
                                None
                            } else {
                                Some(auto_cache_preview.map_or(4096, |(_, mib)| mib.max(256)))
                            };
                        }
                        if let Some(mib) = preset.moe_cache_mib.as_mut() {
                            stepper_u32(ui, "moe_cache_mib", mib, (0, 65536), 256, "", 116.0);
                            ui.label(
                                eframe::egui::RichText::new(if *mib == 0 {
                                    "disabled"
                                } else {
                                    "MiB"
                                })
                                .font(regular_font(type_scale::LABEL))
                                .color(pal.text_3),
                            );
                        } else {
                            let hint = match auto_cache_preview {
                                Some((a, mib)) if a.is_offloading() && mib > 0 => {
                                    format!("auto: {mib} MiB")
                                }
                                Some((enif_core::MoeOffloadAction::FirstNLayers(_), _)) => {
                                    "auto: 0 MiB (static -ncmoe)".to_string()
                                }
                                Some((a, _)) if a.is_offloading() => {
                                    "auto: off (low VRAM)".to_string()
                                }
                                Some((_, _)) => "auto: fits on GPU".to_string(),
                                None => "auto-sized from VRAM".to_string(),
                            };
                            ui.label(
                                eframe::egui::RichText::new(hint)
                                    .font(mono_font(type_scale::LABEL))
                                    .color(pal.text_3),
                            );
                        }
                    }),
                ),
                (
                    "MoE Direct I/O",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        segmented_h(
                            ui,
                            "moe_direct_io",
                            &mut preset.moe_direct_io,
                            &[
                                (MoeDirectIoMode::Auto, "Auto"),
                                (MoeDirectIoMode::ForceOn, "Force On"),
                                (MoeDirectIoMode::ForceOff, "Force Off"),
                            ],
                            metrics::CONTROL_H_SM,
                        );
                        ui.label(
                            eframe::egui::RichText::new("NVMe streaming")
                                .font(regular_font(type_scale::LABEL))
                                .color(pal.text_3),
                        );
                    }),
                ),
                (
                    "Residency",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        ui.spacing_mut().item_spacing.x = 16.0;
                        toggle(ui, &mut preset.keep_loaded, "Keep loaded (pin)");
                        toggle(ui, &mut preset.load_on_startup, "Load on startup");
                    }),
                ),
            ];
            (left_rows, right_rows)
        }
    };

    let row_count = left_rows.len().max(right_rows.len());
    let area = Rect::from_min_size(
        ui.cursor().min,
        vec2(ui.available_width(), PROP_ROW_H * row_count as f32),
    );
    ui.advance_cursor_after_rect(area);
    let col_gap = 40.0;
    let col_w = (area.width() - col_gap) / 2.0;
    let label_w = (col_w * 0.3).clamp(120.0, 160.0);
    let painter = ui.painter().clone();
    vline(
        &painter,
        area.left() + col_w + col_gap / 2.0,
        area.top() + 6.0,
        area.bottom() - 6.0,
    );

    for (col, rows) in [(0, left_rows), (1, right_rows)] {
        let x = area.left() + col as f32 * (col_w + col_gap);
        for (i, (label, f)) in rows.into_iter().enumerate() {
            let r = Rect::from_min_size(
                pos2(x, area.top() + i as f32 * PROP_ROW_H),
                vec2(col_w, PROP_ROW_H),
            );
            if i > 0 {
                painter.line_segment(
                    [r.left_top(), r.right_top()],
                    Stroke::new(1.0, pal.line_soft),
                );
            }
            painter.text(
                pos2(r.left(), r.center().y),
                Align2::LEFT_CENTER,
                label,
                regular_font(type_scale::BODY),
                pal.text_2,
            );
            let cr = Rect::from_min_max(pos2(r.left() + label_w, r.top()), r.max);
            place(ui, cr, Layout::left_to_right(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.push_id((col, i), |ui| f(ui, preset));
            });
        }
    }

    if matches!(target_engine, ModelEngine::LlamaCpp | ModelEngine::Mlx) {
        ui.add_space(10.0);
        hairline(ui);
        ui.add_space(8.0);
        ui.label(overline("Advanced / Distributed"));
        ui.add_space(6.0);
        if target_engine == ModelEngine::LlamaCpp {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                ui.label(regular("RPC servers", type_scale::LABEL, pal.text_2));
                let rpc_id = ui
                    .scope_id()
                    .with(("rpc_draft", current.as_deref().unwrap_or("__default__")));
                let mut rpc_txt = ui
                    .ctx()
                    .data(|d| d.get_temp::<String>(rpc_id))
                    .unwrap_or_else(|| preset.rpc_servers.join(", "));
                let resp = text_field(
                    ui,
                    &mut rpc_txt,
                    "host:port, host2:port (llama.cpp --rpc)",
                    (ui.available_width() - 12.0).max(200.0),
                    FieldOpts {
                        mono: true,
                        height: Some(metrics::CONTROL_H_SM + 2.0),
                        ..Default::default()
                    },
                );
                if resp.changed() {
                    preset.rpc_servers = rpc_txt
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                        .collect();
                    ui.ctx().data_mut(|d| d.insert_temp(rpc_id, rpc_txt));
                } else if !resp.has_focus() {
                    ui.ctx().data_mut(|d| d.remove::<String>(rpc_id));
                }
            });
        }
        if target_engine == ModelEngine::Mlx {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                ui.label(regular("MLX KV bits", type_scale::LABEL, pal.text_2));
                let mut kv_choice = preset.mlx_kv_bits.unwrap_or(0);
                if segmented_h(
                    ui,
                    "mlx_kv_bits",
                    &mut kv_choice,
                    &[(0, "None"), (4, "4-bit"), (8, "8-bit")],
                    metrics::CONTROL_H_SM,
                ) {
                    preset.mlx_kv_bits = (kv_choice != 0).then_some(kv_choice);
                }
                ui.label(regular("Cache limit (MiB)", type_scale::LABEL, pal.text_2));
                let mut auto_cache = preset.mlx_cache_limit_mib.is_none();
                if toggle(ui, &mut auto_cache, "Auto").changed() {
                    preset.mlx_cache_limit_mib = if auto_cache { None } else { Some(4096) };
                }
                if let Some(mib) = preset.mlx_cache_limit_mib.as_mut() {
                    stepper_u32(ui, "mlx_cache_mib", mib, (256, 131_072), 256, "", 104.0);
                }
            });
            ui.add_space(8.0);
            let mut dist_on = preset.mlx_distributed.as_ref().is_some_and(|d| d.enabled);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                if toggle(ui, &mut dist_on, "MLX distributed (mlx.launch)").changed() {
                    let dist = preset
                        .mlx_distributed
                        .get_or_insert_with(MlxDistributedConfig::default);
                    dist.enabled = dist_on;
                }
                if dist_on {
                    let dist = preset
                        .mlx_distributed
                        .get_or_insert_with(MlxDistributedConfig::default);
                    segmented_h(
                        ui,
                        "mlx_dist_backend",
                        &mut dist.backend,
                        &[
                            (MlxDistributedBackend::Auto, "Auto"),
                            (MlxDistributedBackend::Ring, "ring"),
                            (MlxDistributedBackend::Jaccl, "jaccl"),
                            (MlxDistributedBackend::JacclRing, "jaccl-ring"),
                            (MlxDistributedBackend::Mpi, "mpi"),
                        ],
                        metrics::CONTROL_H_SM,
                    );
                    segmented_h(
                        ui,
                        "mlx_dist_strategy",
                        &mut dist.strategy,
                        &[
                            (MlxParallelStrategy::Pipeline, "Pipeline"),
                            (MlxParallelStrategy::Tensor, "Tensor"),
                        ],
                        metrics::CONTROL_H_SM,
                    );
                }
            });
            if dist_on {
                let dist = preset
                    .mlx_distributed
                    .get_or_insert_with(MlxDistributedConfig::default);
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    ui.label(regular("Hosts", type_scale::LABEL, pal.text_2));
                    let hosts_id = ui.scope_id().with((
                        "mlx_hosts_draft",
                        current.as_deref().unwrap_or("__default__"),
                    ));
                    let mut hosts_txt = ui
                        .ctx()
                        .data(|d| d.get_temp::<String>(hosts_id))
                        .unwrap_or_else(|| dist.hosts.join(", "));
                    let h_resp = text_field(
                        ui,
                        &mut hosts_txt,
                        "mac1.local, mac2.local",
                        240.0,
                        FieldOpts {
                            mono: true,
                            height: Some(metrics::CONTROL_H_SM + 2.0),
                            ..Default::default()
                        },
                    );
                    if h_resp.changed() {
                        dist.hosts = hosts_txt
                            .split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string)
                            .collect();
                        ui.ctx().data_mut(|d| d.insert_temp(hosts_id, hosts_txt));
                    } else if !h_resp.has_focus() {
                        ui.ctx().data_mut(|d| d.remove::<String>(hosts_id));
                    }
                    ui.label(regular("Hostfile", type_scale::LABEL, pal.text_2));
                    let mut hf_txt = dist
                        .hostfile
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_default();
                    if text_field(
                        ui,
                        &mut hf_txt,
                        "Optional path to hostfile",
                        (ui.available_width() - 12.0).max(160.0),
                        FieldOpts {
                            mono: true,
                            height: Some(metrics::CONTROL_H_SM + 2.0),
                            ..Default::default()
                        },
                    )
                    .changed()
                    {
                        let t = hf_txt.trim();
                        dist.hostfile = (!t.is_empty()).then(|| std::path::PathBuf::from(t));
                    }
                });
            }
        }
    }

    if let Some(sd) = target_model.as_ref().and_then(|m| m.sd_components.as_ref()) {
        let mut paired = Vec::new();
        if sd.vae_path.is_some() {
            paired.push("VAE");
        }
        if sd.clip_l_path.is_some() {
            paired.push("CLIP-L");
        }
        if sd.clip_g_path.is_some() {
            paired.push("CLIP-G");
        }
        if sd.t5xxl_path.is_some() {
            paired.push("T5-XXL");
        }
        if sd.llm_path.is_some() {
            paired.push("LLM");
        }
        if !paired.is_empty() {
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(overline("Paired components"));
                for name in paired {
                    tag_outline(ui, name);
                }
            });
        }
    }

    ui.add_space(14.0);
    let budget = Rect::from_min_size(
        ui.cursor().min,
        vec2(ui.available_width(), BUDGET_H.min(ui.available_height())),
    );
    painter.line_segment(
        [budget.left_top(), budget.right_top()],
        Stroke::new(1.0, pal.line_soft),
    );
    let budget = budget.shrink2(vec2(0.0, 0.0)).translate(vec2(0.0, 14.0));
    match target_model {
        Some(model) => {
            let total_vram = app.hardware.total_vram_bytes();
            let est = estimate_model_vram(&model, preset, total_vram, app.hardware.ram_total_bytes);
            draw_budget(ui, budget, &est, total_vram, short_model_name(&model.id));
        }
        None => {
            painter.text(
                pos2(budget.left(), budget.top() + 14.0),
                Align2::LEFT_CENTER,
                "VRAM BUDGET",
                semibold_font(type_scale::OVERLINE),
                pal.text_3,
            );
            painter.text(
                pos2(budget.left(), budget.top() + 40.0),
                Align2::LEFT_CENTER,
                "Choose a model in “Applies to” to see its weights, KV cache and compute budget against your GPU.",
                regular_font(type_scale::LABEL),
                pal.text_2,
            );
        }
    }
}

/// Stacked VRAM budget: weights + KV cache + compute reserve vs the GPU ceiling.
fn draw_budget(ui: &Ui, rect: Rect, est: &VramEstimate, total_vram: u64, model: &str) {
    let pal = p();
    let painter = ui.painter();
    let col_w = pal.slots[0];
    let col_kv = pal.violet;
    let col_c = pal.slots[2];

    painter.text(
        pos2(rect.left(), rect.top() + 6.0),
        Align2::LEFT_CENTER,
        "VRAM BUDGET",
        semibold_font(type_scale::OVERLINE),
        pal.text_3,
    );
    let og = painter.layout_no_wrap(
        "VRAM BUDGET".into(),
        semibold_font(type_scale::OVERLINE),
        pal.text_3,
    );
    painter.text(
        pos2(rect.left() + og.size().x + 10.0, rect.top() + 6.0),
        Align2::LEFT_CENTER,
        model,
        regular_font(type_scale::LABEL),
        pal.text_2,
    );
    let active_moe = est.moe_plan.as_ref().filter(|p| p.action.is_offloading());
    let effective_vram = active_moe.map_or(est.total_required_bytes, |p| p.estimated_vram_bytes);
    let effective_weights = active_moe.map_or(est.weights_bytes, |p| {
        p.estimated_vram_bytes
            .saturating_sub(est.kv_cache_bytes)
            .saturating_sub(est.compute_overhead_bytes)
    });

    // Right: total + fit tag.
    let fit_col = fit_color(est.fit);
    let fit_lbl = if active_moe.is_some() && est.fit == enif_core::VramFitLevel::PartialOffload {
        "MOE CACHE".to_string()
    } else {
        est.fit.label().to_uppercase()
    };
    let fg = painter.layout_no_wrap(fit_lbl, semibold_font(type_scale::CAPTION - 1.0), fit_col);
    let tr = Rect::from_min_size(
        pos2(rect.right() - fg.size().x - 10.0, rect.top() - 3.0),
        vec2(fg.size().x + 10.0, 18.0),
    );
    painter.rect_filled(tr, CornerRadius::same(4), fit_soft(est.fit));
    painter.galley(
        pos2(tr.left() + 5.0, tr.center().y - fg.size().y / 2.0),
        fg,
        fit_col,
    );
    painter.text(
        pos2(tr.left() - 10.0, rect.top() + 6.0),
        Align2::RIGHT_CENTER,
        format!(
            "{} of {} GPU",
            format_bytes(effective_vram),
            format_bytes(total_vram)
        ),
        mono_font(type_scale::LABEL),
        pal.text,
    );

    // Bar.
    let bar = Rect::from_min_size(
        pos2(rect.left(), rect.top() + 44.0),
        vec2(rect.width(), 22.0),
    );
    let scale = (effective_vram.max(total_vram) as f64 * BUDGET_SCALE_PAD).max(1.0);
    let px = |b: u64| (b as f64 / scale) as f32 * bar.width();
    painter.rect(
        bar,
        CornerRadius::same(5),
        pal.input,
        Stroke::new(1.0, pal.line_soft),
        StrokeKind::Inside,
    );
    let inner = bar.shrink(2.0);
    let mut x = inner.left();
    for (bytes, col) in [
        (effective_weights, col_w),
        (est.kv_cache_bytes, col_kv),
        (est.compute_overhead_bytes, col_c),
    ] {
        if bytes == 0 {
            continue;
        }
        let w = px(bytes).max(3.0).min(inner.right() - x);
        if w <= 0.0 {
            continue;
        }
        let r = Rect::from_min_size(pos2(x, inner.top()), vec2(w, inner.height()));
        painter.rect_filled(r, CornerRadius::same(3), col);
        x += w + 2.0;
    }
    if total_vram > 0 {
        let cx = bar.left() + px(total_vram);
        if effective_vram > total_vram {
            let over =
                Rect::from_min_max(pos2(cx, bar.top()), pos2(x.min(bar.right()), bar.bottom()));
            painter.rect_filled(over, CornerRadius::ZERO, alpha(pal.red, 0.35));
        }
        painter.line_segment(
            [pos2(cx, bar.top() - 6.0), pos2(cx, bar.bottom() + 6.0)],
            Stroke::new(2.0, pal.text),
        );
        painter.text(
            pos2(cx - 6.0, bar.top() - 10.0),
            Align2::RIGHT_CENTER,
            format!("GPU ceiling {}", format_bytes(total_vram)),
            mono_font(type_scale::CAPTION - 0.5),
            pal.text_2,
        );
    }

    // Legend.
    let ly = bar.bottom() + 20.0;
    let mut lx = rect.left();
    let weights_lbl = if active_moe.is_some() {
        "GPU trunk + cache"
    } else {
        "Weights"
    };
    for (label, bytes, col) in [
        (weights_lbl, effective_weights, col_w),
        ("KV cache", est.kv_cache_bytes, col_kv),
        ("Compute reserve", est.compute_overhead_bytes, col_c),
    ] {
        if bytes == 0 && label == "KV cache" {
            continue;
        }
        painter.rect_filled(
            Rect::from_center_size(pos2(lx + 4.0, ly), vec2(8.0, 8.0)),
            CornerRadius::same(2),
            col,
        );
        let lg = painter.layout_no_wrap(label.into(), regular_font(type_scale::LABEL), pal.text_2);
        let lw = lg.size().x;
        painter.galley(pos2(lx + 14.0, ly - lg.size().y / 2.0), lg, pal.text_2);
        let vg =
            painter.layout_no_wrap(format_bytes(bytes), mono_font(type_scale::LABEL), pal.text);
        let vw = vg.size().x;
        painter.galley(pos2(lx + 20.0 + lw, ly - vg.size().y / 2.0), vg, pal.text);
        lx += 20.0 + lw + vw + 28.0;
    }
    let headroom = total_vram as i128 - effective_vram as i128;
    let (txt, col) = if let Some(plan) = active_moe {
        let summary = plan.short_summary().unwrap_or_default();
        (
            format!(
                "{summary} · {} on host",
                format_bytes(plan.host_expert_bytes)
            ),
            if plan.expected_direct_io {
                pal.violet
            } else {
                pal.amber
            },
        )
    } else if headroom >= 0 {
        (
            format!("{} headroom", format_bytes(headroom as u64)),
            pal.green,
        )
    } else {
        let layers = est
            .recommended_gpu_layers
            .zip(est.total_layers)
            .map(|(r, t)| format!(" · offload {r}/{t} layers"))
            .unwrap_or_default();
        (
            format!("{} over GPU{layers}", format_bytes((-headroom) as u64)),
            pal.amber,
        )
    };
    painter.text(
        pos2(rect.right(), ly),
        Align2::RIGHT_CENTER,
        txt,
        mono_font(type_scale::LABEL),
        col,
    );
}
