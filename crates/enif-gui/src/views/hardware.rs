//! Hardware & Runtime: accelerator telemetry, runtime backend manager and the load preset studio
//! with a live VRAM budget visualizer.

use eframe::egui::{
    Align, Align2, CornerRadius, Frame, Layout, Margin, Rect, RichText, Sense, Stroke, StrokeKind,
    Ui, pos2, vec2,
};
use enif_core::{
    BackendPreference, KvCacheQuant, LoadPreset, LocalModel, MlxDistributedBackend,
    MlxDistributedConfig, MlxParallelStrategy, ModelEngine, MoeDirectIoMode, MoeOffloadMode,
    RopeScaling, SpeculativeMode, SplitMode, VramEstimate, estimate_model_vram, estimate_vram_fit,
    format_bytes,
};
use enif_runtime::ConverterToolKind;
use enif_server::tuner::{TunePhase, TuneStatus, TuneStop, TuneTrial};

use super::{fit_color, fit_soft, short_model_name};
use crate::app::EnifApp;
use crate::backend::BackendCommand;
use crate::theme::{
    alpha, metrics, mono_font, overline, p, regular, regular_font, semibold_font, type_scale,
};
use crate::widgets::{
    Btn, FieldOpts, IconKind, button, button_sm, dropdown, hairline, menu_item, page_header,
    paint_progress, paint_text_fit, panel_at, panel_header, place, segmented_h, slider,
    stepper_u32, tag, tag_outline, text_field, toggle, vline,
};

const DEVICES_H: f32 = 132.0;
const RUNTIME_H: f32 = 158.0;
const COMPANIONS_H: f32 = 266.0;
const CONVERTER_H: f32 = 178.0;
const PROP_ROW_H: f32 = 36.0;
const BUDGET_H: f32 = 104.0;
const DEFAULT_CONTEXT_WARNING: u32 = 65_536;
const DEFAULT_DRAFT_MAX: u32 = 3;
const DEFAULT_CACHE_REUSE: u32 = 256;
const DEFAULT_PROMPT_CACHE_MIB: u32 = 8192;
const MIN_CONTEXT_TOKENS: u32 = 512;
const MAX_CONTEXT_TOKENS: u32 = 1_048_576;
const CONTEXT_QUICK_PICKS: &[(u32, &str)] = &[
    (4096, "4K"),
    (8192, "8K"),
    (16384, "16K"),
    (32768, "32K"),
    (65536, "64K"),
    (131072, "128K"),
    (262144, "256K"),
    (524288, "512K"),
    (1_048_576, "1M"),
];
const SAME_SPEED_THRESHOLD: f64 = 0.02;

/// Mirrors server-side eligibility checks in `crates/enif-server/src/tuner.rs`.
pub(crate) fn is_model_tunable(
    model: &LocalModel,
    preset: &LoadPreset,
    hw: &enif_hw::HardwareSnapshot,
) -> bool {
    match model.engine {
        ModelEngine::Mlx => hw.os == "macos" && hw.arch == "aarch64" && !model.supports_vision(),
        ModelEngine::LlamaCpp => {
            !model.is_embedding()
                && !preset.embeddings
                && !model.is_rerank()
                && !preset.reranking
                && !model.is_speech()
        }
        ModelEngine::WhisperCpp | ModelEngine::StableDiffusionCpp | ModelEngine::Onnx => false,
    }
}

fn format_ctx_short(tokens: u32) -> String {
    if tokens == 1_048_576 {
        "1M".to_string()
    } else if tokens.is_multiple_of(1024) {
        format!("{}K", tokens / 1024)
    } else if tokens >= 1000 {
        format!("{}K", (tokens + 500) / 1000)
    } else {
        tokens.to_string()
    }
}

fn ctx_to_log2(tokens: u32) -> f64 {
    f64::from(tokens.clamp(MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)).log2()
}

fn log2_to_ctx(log_val: f64) -> u32 {
    let raw = log_val.exp2();
    if raw >= f64::from(MAX_CONTEXT_TOKENS - 8192) {
        return MAX_CONTEXT_TOKENS;
    }
    let step = if raw < 8192.0 {
        512.0
    } else if raw < 32_768.0 {
        1024.0
    } else if raw < 131_072.0 {
        4096.0
    } else if raw < 524_288.0 {
        8192.0
    } else {
        16_384.0
    };
    let snapped = (raw / step).round() * step;
    (snapped as u32).clamp(MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)
}

/// Parses plain token counts (`200000`, `1,048,576`) and suffix shorthand (`256k`, `1m`).
fn parse_context_input(raw: &str) -> Option<u32> {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| !matches!(c, ',' | '_' | ' '))
        .collect::<String>()
        .to_ascii_lowercase();
    if cleaned.is_empty() {
        return None;
    }
    let value = if let Some(prefix) = cleaned.strip_suffix('m') {
        let num = prefix.parse::<f64>().ok()?;
        if !num.is_finite() || num <= 0.0 {
            return None;
        }
        (num * 1_048_576.0).round()
    } else if let Some(prefix) = cleaned.strip_suffix('k') {
        let num = prefix.parse::<f64>().ok()?;
        if !num.is_finite() || num <= 0.0 {
            return None;
        }
        (num * 1024.0).round()
    } else {
        cleaned.parse::<f64>().ok()?
    };
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    Some(
        (value.round() as u64).clamp(u64::from(MIN_CONTEXT_TOKENS), u64::from(MAX_CONTEXT_TOKENS))
            as u32,
    )
}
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
    let pal = p();
    page_header(
        ui,
        "Presets",
        "Default and per-model launch settings, pinned residency, live VRAM budget, and auto-tune",
        |_| {},
    );
    ui.add_space(8.0);

    Frame::NONE
        .fill(pal.surface)
        .stroke(Stroke::new(1.0, pal.line))
        .corner_radius(CornerRadius::same(metrics::PANEL_RADIUS))
        .inner_margin(Margin::same(metrics::PANEL_PAD as i8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            draw_studio(app, ui);
        });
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
                    app.runtime_build_draft.clear();
                    app.save_config();
                }
                ui.add_enabled_ui(!busy, |ui| {
                    if button(ui, Btn::Primary, Some(IconKind::Download), &label).clicked() {
                        app.start_auto_install_runtime();
                    }
                    if let Some(bin) = app
                        .runtime_binary
                        .as_ref()
                        .filter(|b| b.source == enif_runtime::RuntimeSource::Managed)
                        && button(ui, Btn::Ghost, Some(IconKind::Refresh), "Roll back").clicked()
                    {
                        app.send(BackendCommand::RollbackRuntime {
                            engine: ModelEngine::LlamaCpp,
                            backend: bin.backend,
                        });
                    }
                });
            });
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let busy = app.runtime_install_progress.is_some();
                ui.label(regular("Build pin", type_scale::LABEL, pal.text_2));
                let input_w = (ui.available_width() - 320.0).clamp(110.0, 200.0);
                let resp = text_field(
                    ui,
                    &mut app.runtime_build_draft,
                    "latest (e.g. b5123)",
                    input_w,
                    FieldOpts {
                        mono: true,
                        height: Some(metrics::CONTROL_H_SM + 2.0),
                        ..Default::default()
                    },
                );
                let trimmed = app.runtime_build_draft.trim();
                let desired = (!trimmed.is_empty()).then(|| trimmed.to_string());
                let dirty = desired != app.config.runtime_build;
                if button(ui, Btn::Secondary, Some(IconKind::Check), "Save").clicked()
                    || (resp.lost_focus() && ui.input(|i| i.key_pressed(eframe::egui::Key::Enter)))
                {
                    app.config.runtime_build = desired.clone();
                    app.save_config();
                    app.push_toast(
                        match &desired {
                            Some(tag) => format!("Pinned llama.cpp build to {tag}"),
                            None => "Cleared llama.cpp build pin (latest)".to_string(),
                        },
                        false,
                    );
                }
                ui.add_enabled_ui(!busy && (dirty || desired.is_some()), |ui| {
                    if button(ui, Btn::Ghost, Some(IconKind::Download), "Install").clicked() {
                        app.config.runtime_build = desired;
                        app.save_config();
                        app.start_auto_install_runtime();
                    }
                });
                if button(ui, Btn::Ghost, Some(IconKind::Folder), "Custom binary…").clicked()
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
                                && button(ui, Btn::Ghost, Some(IconKind::Refresh), "Roll back")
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
    let mut open_tune_id: Option<String> = None;
    let models: Vec<(String, bool)> = app
        .local_models
        .iter()
        .map(|m| (m.id.clone(), app.config.model_presets.contains_key(&m.id)))
        .collect();
    let current = app.selected_preset_target.clone();
    let header_model = current
        .as_ref()
        .and_then(|id| app.local_models.iter().find(|m| &m.id == id));
    let header_engine = header_model.map_or(ModelEngine::LlamaCpp, |m| m.engine);
    let header_tunable = header_model.is_some_and(|m| {
        let p = app.config.preset_for(&m.id);
        is_model_tunable(m, &p, &app.hardware)
    });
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
        if header_tunable
            && let Some(id) = current.as_ref()
            && button(ui, Btn::Ghost, Some(IconKind::Activity), "Auto-tune").clicked()
        {
            open_tune_id = Some(id.clone());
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
    if let Some(id) = open_tune_id {
        app.open_tune_for_model(&id);
        return;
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
    if target_engine == ModelEngine::LlamaCpp {
        draw_context_length_strip(
            ui,
            preset,
            target_model.as_ref().and_then(|m| m.context_length()),
        );
        ui.add_space(8.0);
        hairline(ui);
        ui.add_space(8.0);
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
        ModelEngine::Mlx => (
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
                    "KV cache bits",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut kv_choice = preset.mlx_kv_bits.unwrap_or(0);
                        if segmented_h(
                            ui,
                            "mlx_kv_bits",
                            &mut kv_choice,
                            &[
                                (0, "Auto"),
                                (2, "2"),
                                (3, "3"),
                                (4, "4"),
                                (6, "6"),
                                (8, "8"),
                            ],
                            metrics::CONTROL_H_SM,
                        ) {
                            preset.mlx_kv_bits = (kv_choice != 0).then_some(kv_choice);
                        }
                    }),
                ),
                (
                    "KV group size",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut auto_group = preset.mlx_kv_group_size.is_none();
                        if toggle(ui, &mut auto_group, "Auto").changed() {
                            preset.mlx_kv_group_size = if auto_group { None } else { Some(64) };
                        }
                        if let Some(group) = preset.mlx_kv_group_size.as_mut() {
                            stepper_u32(ui, "mlx_kv_group", group, (1, 4096), 32, "", 96.0);
                        } else {
                            ui.label(
                                eframe::egui::RichText::new("MLX default")
                                    .font(regular_font(type_scale::LABEL))
                                    .color(pal.text_3),
                            );
                        }
                    }),
                ),
                (
                    "Metal cache limit",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut auto_cache = preset.mlx_cache_limit_mib.is_none();
                        if toggle(ui, &mut auto_cache, "Auto").changed() {
                            preset.mlx_cache_limit_mib = if auto_cache { None } else { Some(4096) };
                        }
                        if let Some(mib) = preset.mlx_cache_limit_mib.as_mut() {
                            stepper_u32(ui, "mlx_cache_mib", mib, (0, 1_048_576), 256, "", 104.0);
                            ui.label(regular("MiB", type_scale::CAPTION, pal.text_3));
                        } else {
                            ui.label(
                                eframe::egui::RichText::new("MLX default")
                                    .font(regular_font(type_scale::LABEL))
                                    .color(pal.text_3),
                            );
                        }
                    }),
                ),
                (
                    "Prompt cache size",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut auto_sz = preset.mlx_prompt_cache_size.is_none();
                        if toggle(ui, &mut auto_sz, "Auto").changed() {
                            preset.mlx_prompt_cache_size = if auto_sz { None } else { Some(10) };
                        }
                        if let Some(sz) = preset.mlx_prompt_cache_size.as_mut() {
                            stepper_u32(ui, "mlx_pc_size", sz, (0, 10_000), 1, "", 96.0);
                            ui.label(regular("entries", type_scale::CAPTION, pal.text_3));
                        }
                    }),
                ),
                (
                    "Prompt cache budget",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut auto_b = preset.mlx_prompt_cache_bytes_mib.is_none();
                        if toggle(ui, &mut auto_b, "Auto").changed() {
                            preset.mlx_prompt_cache_bytes_mib =
                                if auto_b { None } else { Some(2048) };
                        }
                        if let Some(mib) = preset.mlx_prompt_cache_bytes_mib.as_mut() {
                            stepper_u32(ui, "mlx_pc_mib", mib, (0, 1_048_576), 256, "", 104.0);
                            ui.label(regular("MiB", type_scale::CAPTION, pal.text_3));
                        }
                    }),
                ),
            ],
            vec![
                (
                    "LoRA adapter path",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut txt = preset
                            .mlx_adapter_path
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_default();
                        if text_field(
                            ui,
                            &mut txt,
                            "Optional --adapter-path",
                            (ui.available_width() - 8.0).max(120.0),
                            FieldOpts {
                                mono: true,
                                height: Some(metrics::CONTROL_H_SM + 2.0),
                                ..Default::default()
                            },
                        )
                        .changed()
                        {
                            let t = txt.trim();
                            preset.mlx_adapter_path =
                                (!t.is_empty()).then(|| std::path::PathBuf::from(t));
                        }
                    }),
                ),
                (
                    "Draft model path",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut txt = preset
                            .mlx_draft_model
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_default();
                        if text_field(
                            ui,
                            &mut txt,
                            "Optional --draft-model",
                            (ui.available_width() - 8.0).max(120.0),
                            FieldOpts {
                                mono: true,
                                height: Some(metrics::CONTROL_H_SM + 2.0),
                                ..Default::default()
                            },
                        )
                        .changed()
                        {
                            let t = txt.trim();
                            preset.mlx_draft_model =
                                (!t.is_empty()).then(|| std::path::PathBuf::from(t));
                        }
                    }),
                ),
                (
                    "Trust remote code",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        toggle(
                            ui,
                            &mut preset.mlx_trust_remote_code,
                            "Allow custom Python code (--trust-remote-code)",
                        );
                    }),
                ),
                (
                    "Extra CLI args",
                    Box::new(|ui: &mut Ui, preset: &mut LoadPreset| {
                        let mut joined = preset.extra_args.join(" ");
                        if text_field(
                            ui,
                            &mut joined,
                            "--max-tokens 4096",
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
        ModelEngine::LlamaCpp => {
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

    if target_engine == ModelEngine::Mlx {
        if preset.mlx_kv_bits.is_some() {
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                tag(ui, "BATCHING OFF", pal.amber, pal.amber_soft);
                ui.label(regular(
                    "Quantized KV cache disables continuous batching in mlx_lm.server.",
                    type_scale::LABEL,
                    pal.amber,
                ));
            });
        }
        ui.add_space(10.0);
        hairline(ui);
        ui.add_space(8.0);
        ui.label(overline("MLX Distributed"));
        ui.add_space(6.0);
        let mut dist_on = preset.mlx_distributed.as_ref().is_some_and(|d| d.enabled);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(12.0, 6.0);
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
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                ui.label(regular(
                    "Distributed VRAM pool (MiB)",
                    type_scale::LABEL,
                    pal.text_2,
                ));
                let mut auto_pool = preset.distributed_vram_mib.is_none();
                if toggle(ui, &mut auto_pool, "Auto (scale local)").changed() {
                    preset.distributed_vram_mib = if auto_pool { None } else { Some(49_152) };
                }
                if let Some(mib) = preset.distributed_vram_mib.as_mut() {
                    let mut mib_u32 = (*mib).min(u64::from(u32::MAX)) as u32;
                    stepper_u32(
                        ui,
                        "distributed_vram_mib",
                        &mut mib_u32,
                        (1024, 16_777_216),
                        1024,
                        "",
                        116.0,
                    );
                    *mib = u64::from(mib_u32);
                }
            });
        }
    }

    if target_engine == ModelEngine::LlamaCpp {
        ui.add_space(10.0);
        hairline(ui);
        ui.add_space(8.0);
        ui.label(overline("Inference & Sampling"));
        ui.add_space(6.0);

        // Context warning threshold + inline alert when exceeded.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            ui.label(regular("Context warning", type_scale::LABEL, pal.text_2));
            let mut warn_on = preset.context_warning_above.is_some();
            if toggle(ui, &mut warn_on, "Warn above").changed() {
                preset.context_warning_above = if warn_on {
                    Some(preset.context_length.min(DEFAULT_CONTEXT_WARNING))
                } else {
                    None
                };
            }
            if let Some(limit) = preset.context_warning_above.as_mut() {
                context_number_field(ui, "ctx_warn_above", limit, 114.0);
                ui.label(regular("tokens", type_scale::LABEL, pal.text_3));
            }
            if let Some(limit) = preset.context_warning_above
                && preset.context_length > limit
            {
                tag(
                    ui,
                    &format!("Context {} > warning {limit}", preset.context_length),
                    pal.amber,
                    pal.amber_soft,
                );
            }
        });
        ui.add_space(8.0);

        // Speculative decoding (MTP).
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            ui.label(regular(
                "Speculative decoding",
                type_scale::LABEL,
                pal.text_2,
            ));
            let mut mtp_on = preset.speculative == SpeculativeMode::Mtp;
            if toggle(ui, &mut mtp_on, "MTP draft heads").changed() {
                preset.speculative = if mtp_on {
                    SpeculativeMode::Mtp
                } else {
                    SpeculativeMode::Off
                };
            }
            if preset.speculative == SpeculativeMode::Mtp {
                let mut auto_draft = preset.spec_draft_max.is_none();
                if toggle(ui, &mut auto_draft, "Auto draft").changed() {
                    preset.spec_draft_max = if auto_draft {
                        None
                    } else {
                        Some(DEFAULT_DRAFT_MAX)
                    };
                }
                if let Some(draft) = preset.spec_draft_max.as_mut() {
                    stepper_u32(ui, "spec_draft_max", draft, (1, 16), 1, "", 92.0);
                    ui.label(regular("tokens", type_scale::LABEL, pal.text_3));
                }
            } else {
                ui.label(regular(
                    "Multi-token prediction (forces 1 slot)",
                    type_scale::CAPTION,
                    pal.text_3,
                ));
            }
        });
        ui.add_space(8.0);

        // Prompt cache.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            ui.label(regular("Prompt cache", type_scale::LABEL, pal.text_2));
            let mut reuse_on = preset.cache_reuse.is_some();
            if toggle(ui, &mut reuse_on, "Reuse chunks").changed() {
                preset.cache_reuse = if reuse_on {
                    Some(DEFAULT_CACHE_REUSE)
                } else {
                    None
                };
            }
            if let Some(reuse) = preset.cache_reuse.as_mut() {
                stepper_u32(ui, "cache_reuse", reuse, (1, 8192), 64, "", 104.0);
                ui.label(regular("tok min", type_scale::LABEL, pal.text_3));
            }
            let mut ram_auto = preset.prompt_cache_ram_mib.is_none();
            if toggle(ui, &mut ram_auto, "Auto RAM").changed() {
                preset.prompt_cache_ram_mib = if ram_auto {
                    None
                } else {
                    Some(DEFAULT_PROMPT_CACHE_MIB)
                };
            }
            if let Some(mib) = preset.prompt_cache_ram_mib.as_mut() {
                stepper_u32(
                    ui,
                    "prompt_cache_ram_mib",
                    mib,
                    (0, 1_048_576),
                    256,
                    "",
                    112.0,
                );
                ui.label(regular("MiB", type_scale::LABEL, pal.text_3));
            }
        });
        ui.add_space(8.0);

        // Default sampling parameters.
        let target_key = current.as_deref().unwrap_or("__default__").to_string();
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(10.0, 6.0);
            ui.label(regular("Default sampling", type_scale::LABEL, pal.text_2));
            optional_f32_field(
                ui,
                (&target_key, "temperature"),
                "Temp",
                &mut preset.temperature,
                "–",
                64.0,
            );
            optional_f32_field(
                ui,
                (&target_key, "top_p"),
                "Top-p",
                &mut preset.top_p,
                "–",
                64.0,
            );
            optional_u32_field(
                ui,
                (&target_key, "top_k"),
                "Top-k",
                &mut preset.top_k,
                "–",
                64.0,
            );
            optional_f32_field(
                ui,
                (&target_key, "min_p"),
                "Min-p",
                &mut preset.min_p,
                "–",
                64.0,
            );
            optional_f32_field(
                ui,
                (&target_key, "presence_penalty"),
                "Presence",
                &mut preset.presence_penalty,
                "–",
                64.0,
            );
            optional_f32_field(
                ui,
                (&target_key, "repeat_penalty"),
                "Repeat",
                &mut preset.repeat_penalty,
                "–",
                64.0,
            );
        });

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
        let show_dist_vram = preset.rpc_servers.iter().any(|s| !s.trim().is_empty());
        if show_dist_vram {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                ui.label(regular(
                    "Distributed VRAM pool (MiB)",
                    type_scale::LABEL,
                    pal.text_2,
                ));
                let mut auto_pool = preset.distributed_vram_mib.is_none();
                if toggle(ui, &mut auto_pool, "Auto (scale local)").changed() {
                    preset.distributed_vram_mib = if auto_pool { None } else { Some(49_152) };
                }
                if let Some(mib) = preset.distributed_vram_mib.as_mut() {
                    let mut mib_u32 = (*mib).min(u64::from(u32::MAX)) as u32;
                    stepper_u32(
                        ui,
                        "distributed_vram_mib",
                        &mut mib_u32,
                        (1024, 16_777_216),
                        1024,
                        "",
                        116.0,
                    );
                    *mib = u64::from(mib_u32);
                }
            });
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
    let budget_w = ui.available_width();
    let (budget, _) = ui.allocate_exact_size(vec2(budget_w, BUDGET_H + 14.0), Sense::hover());
    ui.painter().line_segment(
        [budget.left_top(), budget.right_top()],
        Stroke::new(1.0, pal.line_soft),
    );
    let budget = budget.translate(vec2(0.0, 14.0));
    match target_model.as_ref() {
        Some(model) => {
            let total_vram = app.hardware.total_vram_bytes();
            let est = estimate_model_vram(model, preset, total_vram, app.hardware.ram_total_bytes);
            draw_budget(ui, budget, &est, total_vram, short_model_name(&model.id));
        }
        None => {
            ui.painter().text(
                pos2(budget.left(), budget.top() + 14.0),
                Align2::LEFT_CENTER,
                "VRAM BUDGET",
                semibold_font(type_scale::OVERLINE),
                pal.text_3,
            );
            ui.painter().text(
                pos2(budget.left(), budget.top() + 40.0),
                Align2::LEFT_CENTER,
                "Choose a model in “Applies to” to see its weights, KV cache and compute budget against your GPU.",
                regular_font(type_scale::LABEL),
                pal.text_2,
            );
        }
    }

    if let Some(model) = target_model
        .as_ref()
        .filter(|m| is_model_tunable(m, preset, &app.hardware))
    {
        ui.add_space(10.0);
        hairline(ui);
        ui.add_space(10.0);
        let tune_status = app.tune_status.clone();
        let mut tune_cmd: Option<BackendCommand> = None;
        draw_auto_tune(ui, model, tune_status.as_ref(), &mut tune_cmd);
        if let Some(cmd) = tune_cmd {
            app.send(cmd);
        }
    }
}

fn context_number_field(ui: &mut Ui, key: &str, value: &mut u32, width: f32) {
    let id = ui.scope_id().with(("ctx_num_input", key));
    let mut draft = ui
        .ctx()
        .data(|d| d.get_temp::<String>(id))
        .unwrap_or_else(|| value.to_string());
    let resp = text_field(
        ui,
        &mut draft,
        "200000 / 1m",
        width,
        FieldOpts {
            mono: true,
            height: Some(metrics::CONTROL_H_SM + 2.0),
            ..Default::default()
        },
    );
    if resp.changed() {
        if let Some(parsed) = parse_context_input(&draft) {
            *value = parsed;
        }
        ui.ctx().data_mut(|d| d.insert_temp(id, draft));
    } else if resp.lost_focus() {
        if let Some(parsed) = parse_context_input(&draft) {
            *value = parsed;
        }
        ui.ctx().data_mut(|d| d.remove::<String>(id));
    } else if !resp.has_focus() {
        ui.ctx().data_mut(|d| d.remove::<String>(id));
    }
}

fn draw_context_length_strip(ui: &mut Ui, preset: &mut LoadPreset, native_ctx: Option<u32>) {
    let pal = p();
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(8.0, 6.0);
        ui.label(regular("Context length", type_scale::BODY, pal.text_2));
        segmented_h(
            ui,
            "ctx_quick",
            &mut preset.context_length,
            CONTEXT_QUICK_PICKS,
            metrics::CONTROL_H_SM,
        );
        if let Some(native) = native_ctx
            && (MIN_CONTEXT_TOKENS..=MAX_CONTEXT_TOKENS).contains(&native)
            && !CONTEXT_QUICK_PICKS.iter().any(|(v, _)| *v == native)
        {
            let lbl = format!("Native ({})", format_ctx_short(native));
            let kind = if preset.context_length == native {
                Btn::Primary
            } else {
                Btn::Secondary
            };
            if button_sm(ui, kind, None, &lbl).clicked() {
                preset.context_length = native;
            }
        }
    });
    ui.add_space(6.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(10.0, 6.0);
        let mut log_v = ctx_to_log2(preset.context_length);
        let slider_w = (ui.available_width() - 230.0).clamp(180.0, 560.0);
        if slider(
            ui,
            "ctx_log_slider",
            &mut log_v,
            f64::from(MIN_CONTEXT_TOKENS).log2(),
            f64::from(MAX_CONTEXT_TOKENS).log2(),
            0.01,
            slider_w,
        ) {
            preset.context_length = log2_to_ctx(log_v);
        }
        context_number_field(ui, "ctx_exact", &mut preset.context_length, 114.0);
        ui.label(regular("tokens", type_scale::CAPTION, pal.text_3));
        if let Some(trained) = native_ctx
            && preset.context_length > trained
            && preset.rope_scaling == RopeScaling::None
        {
            tag(
                ui,
                &format!("Beyond native {}", format_ctx_short(trained)),
                pal.amber,
                pal.amber_soft,
            );
        }
        if let Some(limit) = preset.context_warning_above
            && preset.context_length > limit
        {
            tag(
                ui,
                &format!("Above warning {}", format_ctx_short(limit)),
                pal.amber,
                pal.amber_soft,
            );
        }
    });
}

fn optional_f32_field(
    ui: &mut Ui,
    key: (&str, &str),
    label: &str,
    value: &mut Option<f32>,
    hint: &str,
    width: f32,
) {
    let pal = p();
    ui.label(regular(label, type_scale::CAPTION, pal.text_3));
    let id = ui.scope_id().with(("sampling_f32", key.0, key.1));
    let mut draft = ui
        .ctx()
        .data(|d| d.get_temp::<String>(id))
        .unwrap_or_else(|| value.map(|v| format!("{v}")).unwrap_or_default());
    let resp = text_field(
        ui,
        &mut draft,
        hint,
        width,
        FieldOpts {
            mono: true,
            height: Some(metrics::CONTROL_H_SM + 2.0),
            ..Default::default()
        },
    );
    if resp.changed() {
        let trimmed = draft.trim();
        if trimmed.is_empty() {
            *value = None;
        } else if let Ok(parsed) = trimmed.parse::<f32>()
            && parsed.is_finite()
        {
            *value = Some(parsed);
        }
        ui.ctx().data_mut(|d| d.insert_temp(id, draft));
    } else if !resp.has_focus() {
        ui.ctx().data_mut(|d| d.remove::<String>(id));
    }
}

fn optional_u32_field(
    ui: &mut Ui,
    key: (&str, &str),
    label: &str,
    value: &mut Option<u32>,
    hint: &str,
    width: f32,
) {
    let pal = p();
    ui.label(regular(label, type_scale::CAPTION, pal.text_3));
    let id = ui.scope_id().with(("sampling_u32", key.0, key.1));
    let mut draft = ui
        .ctx()
        .data(|d| d.get_temp::<String>(id))
        .unwrap_or_else(|| value.map(|v| v.to_string()).unwrap_or_default());
    let resp = text_field(
        ui,
        &mut draft,
        hint,
        width,
        FieldOpts {
            mono: true,
            height: Some(metrics::CONTROL_H_SM + 2.0),
            ..Default::default()
        },
    );
    if resp.changed() {
        let trimmed = draft.trim();
        if trimmed.is_empty() {
            *value = None;
        } else if let Ok(parsed) = trimmed.parse::<u32>() {
            *value = Some(parsed);
        }
        ui.ctx().data_mut(|d| d.insert_temp(id, draft));
    } else if !resp.has_focus() {
        ui.ctx().data_mut(|d| d.remove::<String>(id));
    }
}

fn format_tune_duration(ms: i64) -> String {
    let secs = (ms.max(0) / 1000) as u64;
    if secs < 60 {
        format!("{secs}s")
    } else {
        format!("{}m {}s", secs / 60, secs % 60)
    }
}

fn format_tune_experts(trial: &TuneTrial) -> String {
    match trial.moe_action {
        None => "–".into(),
        Some(enif_core::MoeOffloadAction::None) => "GPU".into(),
        Some(enif_core::MoeOffloadAction::AllCpu) => "All CPU".into(),
        Some(enif_core::MoeOffloadAction::FirstNLayers(n)) => format!("{n}L CPU"),
    }
}

fn format_tune_cache(trial: &TuneTrial) -> String {
    let pin = trial.moe_pin_mib.filter(|m| *m > 0);
    match (trial.moe_cache_mib, pin) {
        (Some(c), Some(p)) if c > 0 => format!("{c} MiB + {p} pin"),
        (_, Some(p)) => format!("{p} MiB pin"),
        (None, None) => "–".into(),
        (Some(0), None) => "Off".into(),
        (Some(c), None) => format!("{c} MiB"),
    }
}

fn format_tune_speed(value: Option<f64>, reference: Option<f64>) -> (String, String, bool) {
    let Some(v) = value else {
        return ("–".into(), String::new(), false);
    };
    let num = if v >= 100.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.1}")
    };
    let Some(r) = reference.filter(|r| *r > 0.0) else {
        return (num, String::new(), false);
    };
    let change = v / r - 1.0;
    if change.abs() < SAME_SPEED_THRESHOLD {
        return (num, String::new(), false);
    }
    let sign = if change > 0.0 { "+" } else { "" };
    (num, format!("{sign}{:.0}%", change * 100.0), change > 0.0)
}

fn format_tune_mlx_kv(trial: &TuneTrial) -> String {
    match trial.preset.mlx_kv_bits {
        None => "Auto (f16)".into(),
        Some(bits) => format!("{bits}-bit"),
    }
}

fn format_tune_setting_tags(trial: &TuneTrial) -> Vec<String> {
    let mut tags = Vec::new();
    if !trial.preset.flash_attention {
        tags.push("FA off".into());
    }
    if trial.preset.kv_cache_k != KvCacheQuant::F16 || trial.preset.kv_cache_v != KvCacheQuant::F16
    {
        let q = if trial.preset.kv_cache_k == trial.preset.kv_cache_v {
            trial.preset.kv_cache_k.cli_value().to_string()
        } else {
            format!(
                "{}/{}",
                trial.preset.kv_cache_k.cli_value(),
                trial.preset.kv_cache_v.cli_value()
            )
        };
        tags.push(format!("KV {q}"));
    }
    match trial.preset.moe_direct_io {
        MoeDirectIoMode::ForceOn => tags.push("DirectIO on".into()),
        MoeDirectIoMode::ForceOff => tags.push("DirectIO off".into()),
        MoeDirectIoMode::Auto => {}
    }
    if trial.preset.speculative == SpeculativeMode::Mtp {
        tags.push("MTP on".into());
    }
    tags
}

pub(crate) fn draw_auto_tune(
    ui: &mut Ui,
    model: &LocalModel,
    status: Option<&TuneStatus>,
    out_cmd: &mut Option<BackendCommand>,
) {
    let pal = p();
    let model_id = model.id.as_str();
    let is_mlx_model = model.engine == ModelEngine::Mlx;
    let any_running = status.is_some_and(|s| s.phase == TunePhase::Running);
    let active_for_model = status.filter(|s| s.model_id == model_id);

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(10.0, 6.0);
        ui.label(overline("Auto-tune"));
        if let Some(st) = active_for_model {
            let summary = match st.phase {
                TunePhase::Running => {
                    let done = st.trials.iter().filter(|t| !t.running).count();
                    format!("Measuring {done} / {}…", st.planned)
                }
                TunePhase::Done => {
                    let end = st.finished_at.unwrap_or_else(chrono::Utc::now);
                    let ms = (end - st.started_at).num_milliseconds();
                    format!("Completed in {}", format_tune_duration(ms))
                }
                TunePhase::Stopped => match st.stop_reason {
                    Some(TuneStop::OtherRequests) => "Stopped (real request arrived)".into(),
                    _ => "Stopped".into(),
                },
                TunePhase::Failed => "Failed".into(),
            };
            ui.label(regular(summary, type_scale::LABEL, pal.text_2));
        } else if any_running {
            ui.label(regular(
                "Another model is currently auto-tuning",
                type_scale::LABEL,
                pal.amber,
            ));
        } else {
            let desc = if is_mlx_model {
                "Sweeps unquantized, 8-bit, and 4-bit KV cache against mlx_lm.server while idle"
            } else {
                "Sweeps micro-batch, Flash Attention, KV quant, MoE offload/DirectIO, and MTP while idle"
            };
            ui.label(regular(desc, type_scale::CAPTION, pal.text_3));
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if active_for_model.is_some_and(|s| s.phase == TunePhase::Running) {
                if button_sm(ui, Btn::Secondary, Some(IconKind::Stop), "Stop").clicked() {
                    *out_cmd = Some(BackendCommand::StopTune);
                }
            } else {
                ui.add_enabled_ui(!any_running, |ui| {
                    if button_sm(ui, Btn::Primary, Some(IconKind::Zap), "Start auto-tune").clicked()
                    {
                        *out_cmd = Some(BackendCommand::StartTune(model_id.to_string()));
                    }
                });
            }
        });
    });

    let Some(st) = active_for_model else {
        return;
    };

    if st.phase == TunePhase::Running && st.planned > 0 {
        let done = st.trials.iter().filter(|t| !t.running).count();
        let frac = (done as f32 / st.planned as f32).clamp(0.0, 1.0);
        ui.add_space(6.0);
        let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 5.0), Sense::hover());
        paint_progress(ui, bar, Some(frac), pal.accent, pal.line_soft);
    }

    let run_error = st.error.as_ref().filter(|_| st.phase == TunePhase::Failed);
    for err in run_error.into_iter().chain(&st.restore_error) {
        ui.add_space(6.0);
        ui.label(regular(err, type_scale::LABEL, pal.red));
    }

    if st.trials.is_empty() {
        return;
    }

    let running = st.phase == TunePhase::Running;
    let is_mlx = st.engine == ModelEngine::Mlx;
    let show_moe = !is_mlx && st.trials.iter().any(|t| t.moe_action.is_some());
    let show_settings = !is_mlx
        && st
            .trials
            .iter()
            .any(|t| !format_tune_setting_tags(t).is_empty());
    let reference = st
        .trials
        .iter()
        .find(|t| t.baseline && t.prefill_tps.is_some())
        .or_else(|| st.trials.iter().find(|t| t.prefill_tps.is_some()));

    let cols = 4 + usize::from(show_settings) + if show_moe { 2 } else { 0 };
    ui.add_space(8.0);
    eframe::egui::Grid::new(ui.scope_id().with("auto_tune_trials"))
        .num_columns(cols)
        .spacing(vec2(16.0, 6.0))
        .striped(true)
        .show(ui, |ui| {
            ui.label(overline(if is_mlx { "KV cache" } else { "Micro-batch" }));
            if show_settings {
                ui.label(overline("Settings"));
            }
            if show_moe {
                ui.label(overline("Experts"));
                ui.label(overline("Cache"));
            }
            ui.label(overline("Prompts (tok/s)"));
            ui.label(overline("Replies (tok/s)"));
            ui.label(overline("Result"));
            ui.end_row();

            for (i, tr) in st.trials.iter().enumerate() {
                ui.label(
                    RichText::new(if is_mlx {
                        format_tune_mlx_kv(tr)
                    } else {
                        format!("{}", tr.preset.ubatch_size)
                    })
                    .font(mono_font(type_scale::LABEL))
                    .color(pal.text),
                );
                if show_settings {
                    let tags = format_tune_setting_tags(tr);
                    if tags.is_empty() {
                        ui.label(regular("–", type_scale::LABEL, pal.text_3));
                    } else {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            for lbl in tags {
                                tag_outline(ui, &lbl);
                            }
                        });
                    }
                }
                if show_moe {
                    ui.label(regular(
                        format_tune_experts(tr),
                        type_scale::LABEL,
                        pal.text_2,
                    ));
                    ui.label(
                        RichText::new(format_tune_cache(tr))
                            .font(mono_font(type_scale::LABEL))
                            .color(pal.text_2),
                    );
                }
                let is_ref = reference.is_some_and(|r| std::ptr::eq(r, tr));
                let (p_val, p_delta, p_pos) = format_tune_speed(
                    tr.prefill_tps,
                    (!is_ref)
                        .then(|| reference.and_then(|r| r.prefill_tps))
                        .flatten(),
                );
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    ui.label(
                        RichText::new(p_val)
                            .font(mono_font(type_scale::LABEL))
                            .color(pal.text),
                    );
                    if !p_delta.is_empty() {
                        ui.label(regular(
                            p_delta,
                            type_scale::CAPTION,
                            if p_pos { pal.green } else { pal.text_3 },
                        ));
                    }
                });
                let (d_val, d_delta, d_pos) = format_tune_speed(
                    tr.decode_tps,
                    (!is_ref)
                        .then(|| reference.and_then(|r| r.decode_tps))
                        .flatten(),
                );
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    ui.label(
                        RichText::new(d_val)
                            .font(mono_font(type_scale::LABEL))
                            .color(pal.text),
                    );
                    if !d_delta.is_empty() {
                        ui.label(regular(
                            d_delta,
                            type_scale::CAPTION,
                            if d_pos { pal.green } else { pal.text_3 },
                        ));
                    }
                });
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if tr.running {
                        ui.label(regular("Measuring…", type_scale::CAPTION, pal.text_3));
                    }
                    if let Some(err) = &tr.error {
                        ui.label(regular(err, type_scale::CAPTION, pal.red));
                    }
                    if tr.baseline {
                        tag_outline(ui, "Saved");
                    }
                    if st.best_balanced == Some(i) {
                        tag(ui, "Best overall", pal.green, pal.green_soft);
                    }
                    if st.best_replies == Some(i) && st.best_balanced != Some(i) {
                        tag(ui, "Fastest replies", pal.accent, pal.accent_soft);
                    }
                    if st.best_long_prompts == Some(i) && st.best_balanced != Some(i) {
                        tag(ui, "Fastest prompts", pal.accent, pal.accent_soft);
                    }
                    if !running && !tr.baseline && tr.prefill_tps.is_some() {
                        let btn_kind = if st.best_balanced == Some(i) {
                            Btn::Primary
                        } else {
                            Btn::Ghost
                        };
                        if button_sm(ui, btn_kind, Some(IconKind::Check), "Apply").clicked() {
                            *out_cmd = Some(BackendCommand::ApplyTune(i));
                        }
                    }
                });
                ui.end_row();
            }
        });

    if let Some(tokens) = reference.and_then(|r| r.prompt_tokens) {
        ui.add_space(6.0);
        let engine_name = if is_mlx {
            "mlx_lm.server"
        } else {
            "llama-server"
        };
        ui.label(regular(
            format!("Measured with a {tokens}-token prompt straight against {engine_name}."),
            type_scale::CAPTION,
            pal.text_3,
        ));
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
