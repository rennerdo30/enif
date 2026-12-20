//! Local Server: the flagship control center. A strip of live tiles (GPU memory, models,
//! throughput, first token, queue), models in memory, how to connect, and the live request
//! inspector. Server status and Start/Stop live in the title bar, so nothing here repeats them.

use eframe::egui::{
    Align, Align2, Color32, CornerRadius, Layout, Rect, RichText, ScrollArea, Sense, Stroke,
    StrokeKind, Ui, pos2, vec2,
};
use enif_core::format_bytes;
use enif_runtime::{LaunchNote, ModelPhase, SlotStatus};
use enif_server::RequestLogEntry;

use super::{format_ms, short_model_name, slot_index};
use crate::app::{EnifApp, NavTab, SnippetLang};
use crate::backend::BackendCommand;
use crate::code::{Lang, highlight};
use crate::theme::{
    alpha, metrics, mono, mono_font, overline, p, regular, regular_font, semibold, semibold_font,
    slot_color, type_scale,
};
use crate::widgets::{
    Btn, FieldOpts, IconKind, MemSeg, button, button_sm, copy_button, draw_icon, dropdown,
    icon_button, menu_item, paint_mem_bar, paint_panel, paint_text_fit, panel_at, panel_header,
    place, ring, scroll_fade, segmented_h, status_dot, stepper_u16, tag, text_field, text_galley,
    toggle, vline,
};

const TILES_H: f32 = 84.0;
const MAIN_H: f32 = 344.0;
const INSPECTOR_MIN_H: f32 = 260.0;
const INSPECTOR_EMPTY_MIN_H: f32 = 150.0;
const CONNECT_FRAC: f32 = 0.36;
const CONNECT_MIN_W: f32 = 360.0;
const CONNECT_MAX_W: f32 = 460.0;
/// Below this canvas width the columns stack vertically (page scrolls).
const STACK_BREAKPOINT: f32 = 1000.0;
const SLOT_ROW_H: f32 = 52.0;
const VISIBLE_SLOT_ROWS: f32 = 3.0;
const DETAIL_MIN_TOTAL_W: f32 = 980.0;
const DETAIL_FRAC: f32 = 0.31;
const CODE_LINE_H: f32 = 16.5;
/// Recent requests feeding the tile values and sparklines.
const RECENT_REQUESTS: usize = 30;
const SPARK_W: f32 = 84.0;
const SPARK_H: f32 = 30.0;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

pub fn draw(app: &mut EnifApp, ui: &mut Ui) {
    let total_w = ui.available_width();
    let gap = metrics::GAP;
    let origin = ui.cursor().min;

    let tiles = Rect::from_min_size(origin, vec2(total_w, TILES_H));
    draw_tiles(app, ui, tiles);

    let stacked = total_w < STACK_BREAKPOINT;
    let cw = if stacked {
        total_w
    } else {
        (total_w * CONNECT_FRAC).clamp(CONNECT_MIN_W, CONNECT_MAX_W)
    };
    let lw = if stacked { total_w } else { total_w - cw - gap };
    let row_top = tiles.bottom() + gap;
    let models_rect = Rect::from_min_size(pos2(origin.x, row_top), vec2(lw, MAIN_H));
    let connect_rect = if stacked {
        Rect::from_min_size(pos2(origin.x, models_rect.bottom() + gap), vec2(cw, MAIN_H))
    } else {
        Rect::from_min_size(pos2(origin.x + lw + gap, row_top), vec2(cw, MAIN_H))
    };

    panel_at(ui, models_rect, |ui| draw_models_panel(app, ui));
    panel_at(ui, connect_rect, |ui| draw_connect_panel(app, ui));

    let insp_top = connect_rect.bottom().max(models_rect.bottom()) + gap;
    let used = insp_top - origin.y;
    let avail = app.canvas_size.y - app.banner_height() - used;
    let insp_h = avail.max(if app.request_logs.is_empty() {
        INSPECTOR_EMPTY_MIN_H
    } else {
        INSPECTOR_MIN_H
    });
    let insp_rect = Rect::from_min_size(pos2(origin.x, insp_top), vec2(total_w, insp_h));
    ui.allocate_rect(Rect::from_min_max(origin, insp_rect.min), Sense::hover());
    panel_at(ui, insp_rect, |ui| draw_inspector(app, ui));
}

// ─────────────────────────────────────────────────────────────────────────────
// Live tiles
// ─────────────────────────────────────────────────────────────────────────────

enum TileViz {
    /// Fraction filled, drawn as a meter along the bottom.
    Meter(f32, Color32),
    /// Recent values, oldest first, drawn as a sparkline on the right.
    Spark(Vec<f64>),
    None,
}

struct Tile {
    label: &'static str,
    value: String,
    unit: String,
    value_color: Color32,
    note: Option<(String, Color32)>,
    viz: TileViz,
}

fn draw_tiles(app: &EnifApp, ui: &mut Ui, rect: Rect) {
    let pal = p();
    let recent: Vec<&RequestLogEntry> = app.request_logs.iter().take(RECENT_REQUESTS).collect();
    let tps: Vec<f64> = recent
        .iter()
        .rev()
        .filter_map(|l| l.tokens_per_sec)
        .collect();
    let ttfts: Vec<f64> = recent
        .iter()
        .rev()
        .filter_map(|l| l.ttft_ms.map(|t| t as f64))
        .collect();
    let avg_tps = (!tps.is_empty()).then(|| tps.iter().sum::<f64>() / tps.len() as f64);
    let median_ttft = {
        let mut sorted = ttfts.clone();
        sorted.sort_by(f64::total_cmp);
        sorted.get(sorted.len() / 2).copied()
    };

    let total = app.hardware.total_vram_bytes();
    let used = app.hardware.used_vram_bytes();
    let vram_frac = if total > 0 {
        used as f32 / total as f32
    } else {
        0.0
    };
    let vram_color = if vram_frac > 0.92 {
        pal.red
    } else if vram_frac > 0.8 {
        pal.amber
    } else {
        pal.accent
    };
    let max = app.scheduler.max_loaded_models.max(1);
    let ready = app.ready_slot_count();
    let loading = app
        .slots
        .iter()
        .filter(|s| s.status == SlotStatus::Loading)
        .count();
    let queued = app.scheduler.queue.len();
    let oldest = app
        .scheduler
        .queue
        .iter()
        .map(|q| q.waiting_ms)
        .max()
        .unwrap_or(0);

    let tiles = [
        Tile {
            label: "GPU memory",
            value: if total > 0 {
                format!("{:.1}", used as f64 / GIB)
            } else {
                "–".into()
            },
            unit: if total > 0 {
                format!("of {:.0} GiB", total as f64 / GIB)
            } else {
                "no GPU".into()
            },
            value_color: pal.text,
            note: None,
            viz: TileViz::Meter(vram_frac, vram_color),
        },
        Tile {
            label: "Models loaded",
            value: ready.to_string(),
            unit: format!("of {max}"),
            value_color: pal.text,
            note: (loading > 0).then(|| (format!("{loading} loading"), pal.accent)),
            viz: TileViz::Meter(ready as f32 / max as f32, pal.accent),
        },
        Tile {
            label: "Throughput",
            value: avg_tps.map_or("–".into(), |t| format!("{t:.1}")),
            unit: "tok/s".into(),
            value_color: pal.text,
            note: avg_tps
                .is_none()
                .then(|| ("no requests yet".to_string(), pal.text_3)),
            viz: TileViz::Spark(tps),
        },
        Tile {
            label: "First token",
            value: median_ttft.map_or("–".into(), |t| format!("{t:.0}")),
            unit: "ms".into(),
            value_color: pal.text,
            note: None,
            viz: TileViz::Spark(ttfts),
        },
        Tile {
            label: "Queue",
            value: queued.to_string(),
            unit: "waiting".into(),
            value_color: if queued > 0 { pal.amber } else { pal.text_3 },
            note: (queued > 0)
                .then(|| (format!("oldest {:.1} s", oldest as f64 / 1000.0), pal.amber)),
            viz: TileViz::None,
        },
    ];

    let gap = metrics::GAP;
    let w = (rect.width() - gap * (tiles.len() as f32 - 1.0)) / tiles.len() as f32;
    let painter = ui.painter().clone();
    for (i, tile) in tiles.iter().enumerate() {
        let r = Rect::from_min_size(
            pos2(rect.left() + i as f32 * (w + gap), rect.top()),
            vec2(w, rect.height()),
        );
        paint_panel(&painter, r);
        let inner = r.shrink2(vec2(16.0, 14.0));
        painter.text(
            inner.left_top() + vec2(0.0, 7.0),
            Align2::LEFT_CENTER,
            tile.label,
            regular_font(type_scale::LABEL),
            pal.text_3,
        );
        let vg = painter.layout_no_wrap(
            tile.value.clone(),
            semibold_font(type_scale::STAT),
            tile.value_color,
        );
        let vsize = vg.size();
        let vy = inner.top() + 20.0;
        painter.galley(pos2(inner.left(), vy), vg, tile.value_color);
        let ug = painter.layout_no_wrap(
            tile.unit.clone(),
            regular_font(type_scale::LABEL),
            pal.text_3,
        );
        let ux = inner.left() + vsize.x + 5.0;
        let usize = ug.size();
        painter.galley(pos2(ux, vy + vsize.y - usize.y - 3.0), ug, pal.text_3);
        if let Some((note, color)) = &tile.note {
            let ng =
                painter.layout_no_wrap(note.clone(), regular_font(type_scale::CAPTION), *color);
            let nx = (ux + usize.x + 10.0).min(inner.right() - ng.size().x);
            painter.galley(pos2(nx, vy + vsize.y - ng.size().y - 3.0), ng, *color);
        }
        match &tile.viz {
            TileViz::Meter(frac, color) => {
                let track = Rect::from_min_max(
                    pos2(r.left() + 16.0, r.bottom() - 10.0),
                    pos2(r.right() - 16.0, r.bottom() - 7.0),
                );
                painter.rect_filled(track, CornerRadius::same(2), pal.raised);
                let fill = Rect::from_min_size(
                    track.min,
                    vec2(
                        (track.width() * frac.clamp(0.0, 1.0)).max(if *frac > 0.0 {
                            3.0
                        } else {
                            0.0
                        }),
                        track.height(),
                    ),
                );
                painter.rect_filled(fill, CornerRadius::same(2), *color);
            }
            TileViz::Spark(values) if values.len() >= 2 => {
                let spark = Rect::from_min_size(
                    pos2(inner.right() - SPARK_W, inner.top() + 22.0),
                    vec2(SPARK_W, SPARK_H),
                );
                if spark.left() > ux + usize.x + 8.0 {
                    sparkline(&painter, spark, values, pal.accent);
                }
            }
            _ => {}
        }
    }
}

fn sparkline(painter: &eframe::egui::Painter, rect: Rect, values: &[f64], color: Color32) {
    let (lo, hi) = values
        .iter()
        .fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    let span = (hi - lo).max(f64::EPSILON);
    let step = rect.width() / (values.len() - 1) as f32;
    let points: Vec<_> = values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            pos2(
                rect.left() + i as f32 * step,
                rect.bottom() - ((v - lo) / span) as f32 * rect.height(),
            )
        })
        .collect();
    painter.add(eframe::egui::Shape::line(
        points.clone(),
        Stroke::new(1.5, color),
    ));
    if let Some(last) = points.last() {
        painter.circle_filled(*last, 2.5, color);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Models in memory (VRAM map + slots + quick load)
// ─────────────────────────────────────────────────────────────────────────────

fn draw_models_panel(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    let max_slots = app.scheduler.max_loaded_models.max(1);
    let has_slots = !app.slots.is_empty();
    panel_header(
        ui,
        "Models in memory",
        // CPU-only ONNX slots take no GPU model slot.
        Some(&format!(
            "{} of {max_slots} slots",
            app.slots.iter().filter(|s| !s.is_cpu_only()).count()
        )),
        |ui| {
            if has_slots && button_sm(ui, Btn::Ghost, Some(IconKind::Eject), "Unload all").clicked()
            {
                app.send(BackendCommand::UnloadAll);
            }
        },
    );
    ui.add_space(10.0);

    // GPU memory map.
    let total = app.hardware.total_vram_bytes();
    let used = app.hardware.used_vram_bytes();
    let w = ui.available_width();
    let (bar, _) = ui.allocate_exact_size(vec2(w, 14.0), Sense::hover());
    let mut segs: Vec<MemSeg> = app
        .slots
        .iter()
        .enumerate()
        .map(|(i, s)| MemSeg {
            bytes: s.estimated_vram_bytes,
            color: slot_color(i),
        })
        .collect();
    let slot_sum: u64 = app.slots.iter().map(|s| s.estimated_vram_bytes).sum();
    let other = used.saturating_sub(slot_sum);
    if other > 0 {
        segs.push(MemSeg {
            bytes: other,
            color: pal.text_4,
        });
    }
    paint_mem_bar(ui.painter(), bar, &segs, total);
    ui.add_space(7.0);
    let free = total.saturating_sub(used.max(slot_sum));
    let (cap, _) = ui.allocate_exact_size(vec2(w, 14.0), Sense::hover());
    let painter = ui.painter();
    if total > 0 {
        // Totals are in the GPU memory tile; this row only names what fills the bar.
        painter.text(
            cap.left_center(),
            Align2::LEFT_CENTER,
            "Planned VRAM per loaded model",
            regular_font(type_scale::CAPTION),
            pal.text_3,
        );
        let mut rx = cap.right();
        let free_txt = format!("{} free", format_bytes(free));
        let fg = painter.layout_no_wrap(free_txt, mono_font(type_scale::CAPTION), pal.text_2);
        rx -= fg.size().x;
        painter.galley(pos2(rx, cap.center().y - fg.size().y / 2.0), fg, pal.text_2);
        // hatched legend swatch for free headroom
        let sw = Rect::from_center_size(pos2(rx - 10.0, cap.center().y), vec2(9.0, 9.0));
        painter.rect(
            sw,
            CornerRadius::same(2),
            pal.input,
            Stroke::new(1.0, pal.line_strong),
            StrokeKind::Inside,
        );
        if other > 0 {
            rx = sw.left() - 14.0;
            let og = painter.layout_no_wrap(
                format!("{} other", format_bytes(other)),
                mono_font(type_scale::CAPTION),
                pal.text_3,
            );
            rx -= og.size().x;
            painter.galley(pos2(rx, cap.center().y - og.size().y / 2.0), og, pal.text_3);
            let sw2 = Rect::from_center_size(pos2(rx - 10.0, cap.center().y), vec2(9.0, 9.0));
            painter.rect_filled(sw2, CornerRadius::same(2), pal.text_4);
        }
    } else {
        painter.text(
            cap.left_center(),
            Align2::LEFT_CENTER,
            "No discrete GPU detected — models run on CPU",
            regular_font(type_scale::CAPTION),
            pal.text_2,
        );
    }
    ui.add_space(10.0);

    // Slot rows.
    let list_h = SLOT_ROW_H * VISIBLE_SLOT_ROWS;
    let mut unload: Option<String> = None;
    let mut preset: Option<String> = None;
    let row_w = ui.available_width();
    let (list_rect, _) = ui.allocate_exact_size(vec2(row_w, list_h), Sense::hover());
    place(ui, list_rect, Layout::top_down(Align::Min), |ui| {
        if app.slots.is_empty() {
            let r = ui.max_rect();
            let painter = ui.painter();
            painter.rect_stroke(
                r.shrink(1.0),
                CornerRadius::same(8),
                Stroke::new(1.0, pal.line),
                StrokeKind::Inside,
            );
            let title = "No models in memory";
            let hint = if app.runtime_binary.is_none() {
                "Pick a model below — Enif installs the runtime, then loads it."
            } else if app.config.server.jit_load {
                "Load one below, or call the API with a local model id to load it on demand."
            } else {
                "Load a local model below, or get one from Models."
            };
            painter.text(
                pos2(r.center().x, r.center().y - 9.0),
                Align2::CENTER_CENTER,
                title,
                semibold_font(type_scale::BODY),
                pal.text,
            );
            paint_text_fit(
                painter,
                pos2(r.center().x, r.center().y + 11.0),
                Align2::CENTER_CENTER,
                hint,
                regular_font(type_scale::LABEL),
                pal.text_3,
                r.width() - 24.0,
            );
            return;
        }
        ScrollArea::vertical()
            .id_salt("slot_rows")
            .max_height(list_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                for (i, slot) in app.slots.iter().enumerate() {
                    let (r, resp) = ui.allocate_exact_size(
                        vec2(ui.available_width(), SLOT_ROW_H),
                        Sense::hover(),
                    );
                    let painter = ui.painter();
                    if resp.hovered() {
                        painter.rect_filled(r, CornerRadius::same(6), alpha(pal.hover, 0.5));
                    }
                    if i > 0 {
                        painter.line_segment(
                            [r.left_top(), r.right_top()],
                            Stroke::new(1.0, pal.line_soft),
                        );
                    }
                    let col = slot_color(i);
                    // Memory ring: slot share of total VRAM.
                    let frac = if total > 0 {
                        slot.estimated_vram_bytes as f32 / total as f32
                    } else {
                        0.0
                    };
                    let rc = pos2(r.left() + 20.0, r.center().y);
                    ring(painter, rc, 14.0, 3.5, frac, col);
                    painter.text(
                        rc,
                        Align2::CENTER_CENTER,
                        format!("{:.0}%", frac * 100.0),
                        semibold_font(type_scale::CAPTION - 1.5),
                        pal.text_2,
                    );

                    let actions_w = 92.0;
                    let tx = r.left() + 46.0;
                    let text_w = r.right() - actions_w - tx - 8.0;
                    let sched = app
                        .scheduler
                        .models
                        .iter()
                        .find(|m| m.model_id == slot.model_id);
                    let running = sched.map_or(0, |m| m.in_flight);
                    let running_txt = format!("{running} running");
                    let (status_col, status_txt) = match &slot.status {
                        SlotStatus::Ready
                            if sched.is_some_and(|m| m.phase == ModelPhase::Draining) =>
                        {
                            (pal.amber, "Finishing")
                        }
                        SlotStatus::Ready if running > 0 => (pal.green, running_txt.as_str()),
                        SlotStatus::Ready => (pal.green, "Ready"),
                        SlotStatus::Loading => (pal.amber, "Loading"),
                        SlotStatus::Unloading => (pal.text_3, "Unloading"),
                        SlotStatus::Error(_) => (pal.red, "Error"),
                    };
                    // Drop lower-priority meta (port, backend) before eliding the name.
                    let name_font = semibold_font(type_scale::BODY);
                    let natural = painter
                        .layout_no_wrap(
                            short_model_name(&slot.model_id).to_string(),
                            name_font.clone(),
                            pal.text,
                        )
                        .size()
                        .x;
                    let size_txt = format_bytes(slot.estimated_vram_bytes);
                    let backend_txt = slot.backend.short_name().to_uppercase();
                    let candidates = [
                        format!("{size_txt}    {backend_txt} on port {}", slot.port),
                        format!("{size_txt}    {backend_txt}"),
                        size_txt.clone(),
                    ];
                    let mut mg = painter.layout_no_wrap(
                        candidates[2].clone(),
                        regular_font(type_scale::CAPTION),
                        pal.text_3,
                    );
                    for cand in &candidates {
                        let g = painter.layout_no_wrap(
                            cand.clone(),
                            regular_font(type_scale::CAPTION),
                            pal.text_3,
                        );
                        if text_w - g.size().x - 16.0 >= natural {
                            mg = g;
                            break;
                        }
                    }
                    let name_w = (text_w - mg.size().x - 16.0).max(80.0);
                    paint_text_fit(
                        painter,
                        pos2(tx, r.center().y - 9.0),
                        Align2::LEFT_CENTER,
                        short_model_name(&slot.model_id),
                        semibold_font(type_scale::BODY),
                        pal.text,
                        name_w,
                    );
                    painter.galley(
                        pos2(
                            r.right() - actions_w - 8.0 - mg.size().x,
                            r.center().y - 9.0 - mg.size().y / 2.0,
                        ),
                        mg,
                        pal.text_3,
                    );
                    // Second line: status + preset pills.
                    let y2 = r.center().y + 10.0;
                    status_dot(painter, pos2(tx + 3.5, y2), status_col, None);
                    let sg = painter.layout_no_wrap(
                        status_txt.into(),
                        semibold_font(type_scale::CAPTION),
                        status_col,
                    );
                    let mut px = tx + 12.0;
                    painter.galley(pos2(px, y2 - sg.size().y / 2.0), sg.clone(), status_col);
                    px += sg.size().x + 10.0;
                    let pills = preset_pills(
                        slot.engine,
                        &slot.preset,
                        slot.moe_plan.as_ref(),
                        &slot.launch_notes,
                    );
                    for pill in pills {
                        let g = painter.layout_no_wrap(
                            pill,
                            mono_font(type_scale::CAPTION - 1.0),
                            pal.text_2,
                        );
                        let pw = g.size().x + 10.0;
                        if px + pw > r.right() - actions_w - 8.0 {
                            break;
                        }
                        let pr = Rect::from_min_size(pos2(px, y2 - 8.0), vec2(pw, 16.0));
                        painter.rect_filled(pr, CornerRadius::same(4), pal.raised);
                        painter.galley(
                            pos2(pr.left() + 5.0, pr.center().y - g.size().y / 2.0),
                            g,
                            pal.text_2,
                        );
                        px += pw + 5.0;
                    }

                    let ar = Rect::from_min_max(
                        pos2(r.right() - actions_w, r.top()),
                        pos2(r.right() - 4.0, r.bottom()),
                    );
                    let mut child = ui.new_child(
                        eframe::egui::UiBuilder::new()
                            .max_rect(ar)
                            .layout(Layout::right_to_left(Align::Center)),
                    );
                    child.spacing_mut().item_spacing.x = 4.0;
                    child.push_id(i, |ui| {
                        if icon_button(ui, IconKind::Eject, "Unload from memory", 28.0).clicked() {
                            unload = Some(slot.model_id.clone());
                        }
                        if icon_button(ui, IconKind::Sliders, "Edit load preset", 28.0).clicked() {
                            preset = Some(slot.model_id.clone());
                        }
                    });
                }
            });
    });
    if let Some(id) = unload {
        app.send(BackendCommand::UnloadModel(id));
    }
    if let Some(id) = preset {
        app.selected_preset_target = Some(id);
        app.nav = NavTab::Presets;
    }

    ui.add_space(10.0);

    // Quick load bar.
    let load_label = if app.runtime_binary.is_none() {
        "Install & load"
    } else {
        "Load"
    };
    let btn_w = if app.runtime_binary.is_none() {
        136.0
    } else {
        86.0
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let dd_w = ui.available_width() - btn_w - 8.0;
        let selected = app
            .quick_load_model_id
            .as_deref()
            .map(short_model_name)
            .unwrap_or("Choose a local model…")
            .to_string();
        let mut pick: Option<String> = None;
        dropdown(ui, &selected, dd_w, |ui| {
            if app.local_models.is_empty() {
                ui.label(regular(
                    "No local models yet — open Models to get one.",
                    type_scale::LABEL,
                    pal.text_3,
                ));
            }
            for m in &app.local_models {
                let meta = format!("{} · {}", m.quant_display(), format_bytes(m.total_bytes));
                if menu_item(
                    ui,
                    short_model_name(&m.id),
                    &meta,
                    app.quick_load_model_id.as_deref() == Some(m.id.as_str()),
                )
                .clicked()
                {
                    pick = Some(m.id.clone());
                }
            }
        });
        if let Some(id) = pick {
            app.quick_load_model_id = Some(id);
        }
        let enabled = app.quick_load_model_id.is_some();
        let resp = ui
            .add_enabled_ui(enabled, |ui| {
                crate::widgets::button_h(
                    ui,
                    Btn::Primary,
                    Some(if app.runtime_binary.is_none() {
                        IconKind::Download
                    } else {
                        IconKind::Play
                    }),
                    load_label,
                    metrics::CONTROL_H,
                    btn_w,
                )
            })
            .inner;
        if resp.clicked()
            && let Some(id) = app.quick_load_model_id.clone()
        {
            app.load_model_by_id(&id);
        }
    });
}

fn preset_pills(
    engine: enif_core::ModelEngine,
    preset: &enif_core::LoadPreset,
    moe_plan: Option<&enif_core::MoePlan>,
    notes: &[LaunchNote],
) -> Vec<String> {
    let mut v = Vec::new();
    if preset.keep_loaded {
        v.push("Pinned".into());
    }
    match engine {
        enif_core::ModelEngine::WhisperCpp => {
            v.push("STT".into());
            v.push(if preset.gpu_layers == Some(0) {
                "CPU".into()
            } else {
                "GPU".into()
            });
            if preset.flash_attention {
                v.push("FA".into());
            }
            if let Some(lang) = preset
                .whisper_language
                .as_deref()
                .filter(|s| !s.trim().is_empty())
            {
                v.push(format!("lang {lang}"));
            }
            return v;
        }
        enif_core::ModelEngine::StableDiffusionCpp => {
            v.push("IMAGE".into());
            if preset.sd_offload_to_cpu {
                v.push("CPU offload".into());
            }
            if preset.sd_vae_tiling {
                v.push("VAE tile".into());
            }
            if let Some(steps) = preset.sd_steps {
                v.push(format!("{steps} steps"));
            }
            return v;
        }
        enif_core::ModelEngine::Onnx => {
            v.push("ONNX".into());
            v.push(if preset.gpu_layers == Some(0) {
                "CPU".into()
            } else {
                "Auto".into()
            });
            return v;
        }
        enif_core::ModelEngine::Mlx => {
            v.push("MLX".into());
            if let Some(bits) = preset.mlx_kv_bits {
                v.push(format!("KV {bits}b"));
            }
            return v;
        }
        enif_core::ModelEngine::LlamaCpp => {}
    }
    v.push(match preset.gpu_layers {
        None => "GPU all".to_string(),
        Some(0) => "CPU".to_string(),
        Some(n) => format!("GPU {n}L"),
    });
    v.push(format!("ctx {}K", preset.context_length / 1024));
    if preset.flash_attention {
        v.push("FA".into());
    }
    v.push(if preset.kv_cache_k == preset.kv_cache_v {
        format!("KV {}", preset.kv_cache_k.cli_value())
    } else {
        format!(
            "KV {}/{}",
            preset.kv_cache_k.cli_value(),
            preset.kv_cache_v.cli_value()
        )
    });
    if let Some(plan) = moe_plan.filter(|p| p.action.is_offloading()) {
        let mut moe = match plan.action {
            enif_core::MoeOffloadAction::AllCpu => "cmoe".to_string(),
            enif_core::MoeOffloadAction::FirstNLayers(n) => format!("ncmoe {n}"),
            enif_core::MoeOffloadAction::None => String::new(),
        };
        if plan.cache_mib > 0 {
            moe.push_str(&format!(" {}M", plan.cache_mib));
        }
        if plan.pin_mib > 0 {
            moe.push_str(&format!(" +{}M pin", plan.pin_mib));
        }
        v.push(moe);
        if plan.expected_direct_io {
            v.push("DirectIO".into());
        }
    }
    for note in notes {
        match note {
            LaunchNote::MtpOffExpertsInRam => v.push("MTP off".into()),
            LaunchNote::MtpLimitedExpertsInRam => v.push("MTP ≤2".into()),
            LaunchNote::MoreCacheCheckpoints => {}
            LaunchNote::MoePinUnsupported => v.push("Pin skipped".into()),
            LaunchNote::MoePinWarmup => v.push("Pin warmup".into()),
            LaunchNote::MlxKvQuantDisablesBatching => v.push("MLX KV quant (no batching)".into()),
        }
    }
    v
}

// ─────────────────────────────────────────────────────────────────────────────
// Connect: endpoint, access, client snippet; network settings folded away
// ─────────────────────────────────────────────────────────────────────────────

fn draw_connect_panel(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    let settings_open = app.show_server_settings;
    panel_header(
        ui,
        if settings_open {
            "Server settings"
        } else {
            "Connect"
        },
        None,
        |ui| {
            let (icon, label) = if settings_open {
                (IconKind::Close, "Done")
            } else {
                (IconKind::Sliders, "Server settings")
            };
            if button_sm(ui, Btn::Ghost, Some(icon), label).clicked() {
                app.show_server_settings = !settings_open;
            }
        },
    );
    ui.add_space(10.0);
    if settings_open {
        draw_server_settings(app, ui);
        return;
    }

    // Endpoint with copy, or the start action when the gateway is down.
    let endpoint = app.active_endpoint_v1();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        if app.server_running {
            let w = ui.available_width() - 86.0;
            let (r, _) = ui.allocate_exact_size(vec2(w, metrics::CONTROL_H), Sense::hover());
            ui.painter().rect(
                r,
                CornerRadius::same(metrics::CONTROL_RADIUS),
                pal.input,
                Stroke::new(1.0, pal.line),
                StrokeKind::Inside,
            );
            paint_text_fit(
                ui.painter(),
                pos2(r.left() + 10.0, r.center().y),
                Align2::LEFT_CENTER,
                &endpoint,
                mono_font(type_scale::LABEL),
                pal.text,
                w - 20.0,
            );
            copy_button(ui, "connect_endpoint", &endpoint, "Copy", Btn::Secondary);
        } else {
            if button(ui, Btn::Primary, Some(IconKind::Play), "Start server").clicked() {
                app.server_error = None;
                app.send(BackendCommand::StartServer(app.config.clone()));
            }
            if let Some(err) = &app.server_error {
                ui.label(regular(err, type_scale::LABEL, pal.red));
            }
        }
    });
    ui.add_space(8.0);

    // Who can reach it, in plain words.
    let keyed = app
        .config
        .server
        .api_key
        .as_deref()
        .is_some_and(|k| !k.trim().is_empty());
    let lan = app.config.server.host == "0.0.0.0";
    let facts: [(Color32, &str); 2] = [
        if lan {
            (pal.amber, "Reachable from your network")
        } else {
            (pal.green, "Only this computer can connect")
        },
        if keyed {
            (pal.green, "API key required")
        } else {
            (pal.text_3, "No API key required")
        },
    ];
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 16.0;
        for (color, text) in facts {
            let g = text_galley(ui, text, regular_font(type_scale::LABEL), pal.text_2);
            let (r, _) = ui.allocate_exact_size(vec2(g.size().x + 12.0, 18.0), Sense::hover());
            status_dot(
                ui.painter(),
                pos2(r.left() + 3.5, r.center().y),
                color,
                None,
            );
            ui.painter().galley(
                pos2(r.left() + 12.0, r.center().y - g.size().y / 2.0),
                g,
                pal.text_2,
            );
        }
    });
    ui.add_space(10.0);

    let code_rect = Rect::from_min_max(ui.cursor().min, ui.max_rect().max);
    ui.advance_cursor_after_rect(code_rect);
    draw_code_block(app, ui, code_rect);
}

fn draw_server_settings(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    ui.spacing_mut().item_spacing = vec2(10.0, 10.0);

    ui.horizontal(|ui| {
        let mut is_lan = app.config.server.host == "0.0.0.0";
        if segmented_h(
            ui,
            "bind",
            &mut is_lan,
            &[(false, "This computer"), (true, "Network")],
            metrics::CONTROL_H,
        ) {
            app.config.server.host = if is_lan { "0.0.0.0" } else { "127.0.0.1" }.to_string();
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            stepper_u16(
                ui,
                "port",
                &mut app.config.server.port,
                (1024, 65535),
                ":",
                112.0,
            );
            ui.label(overline("Port"));
        });
    });

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 18.0;
        if toggle(
            ui,
            &mut app.config.server.jit_load,
            "Load models on request",
        )
        .on_hover_text("Load a local model automatically when the API asks for it")
        .changed()
        {
            app.save_config();
        }
        if toggle(
            ui,
            &mut app.config.server.cors_enabled,
            "Allow browser apps (CORS)",
        )
        .on_hover_text("Allow browser clients from any origin")
        .changed()
        {
            app.save_config();
        }
    });

    if crate::tray::is_available()
        && toggle(ui, &mut app.minimize_to_tray, "Minimize to tray")
            .on_hover_text("Keep Enif running in the system tray when minimized or closed")
            .changed()
    {
        crate::tray::set_enabled(app.minimize_to_tray);
        if let Err(err) = crate::tray::save_prefs(&crate::tray::GuiPrefs {
            minimize_to_tray: app.minimize_to_tray,
        }) {
            app.push_toast(format!("Failed to save GUI preferences: {err}"), true);
        }
    }

    ui.horizontal(|ui| {
        ui.label(regular(
            "Unload idle models after",
            type_scale::LABEL + 0.5,
            pal.text_2,
        ));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let mut ttl = app.config.server.idle_ttl_secs;
            if segmented_h(
                ui,
                "ttl",
                &mut ttl,
                &[
                    (0, "Never"),
                    (300, "5 min"),
                    (1800, "30 min"),
                    (3600, "1 h"),
                ],
                metrics::CONTROL_H_SM,
            ) {
                app.config.server.idle_ttl_secs = ttl;
                app.save_config();
            }
        });
    });

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let w = ui.available_width() - 36.0;
        let key = app.config.server.api_key.get_or_insert_with(String::new);
        if text_field(
            ui,
            key,
            "API key (leave empty for open access)",
            w,
            FieldOpts {
                password: !app.show_api_key,
                mono: true,
                icon: Some(IconKind::Key),
                height: None,
            },
        )
        .changed()
        {
            app.save_config();
        }
        let (ic, tip) = if app.show_api_key {
            (IconKind::EyeOff, "Hide key")
        } else {
            (IconKind::Eye, "Show key")
        };
        if icon_button(ui, ic, tip, 30.0).clicked() {
            app.show_api_key = !app.show_api_key;
        }
    });

    ui.add_space(4.0);
    ui.label(regular(
        "Address and port changes apply after a restart. Running requests are cut off.",
        type_scale::CAPTION,
        pal.text_3,
    ));
    if button(
        ui,
        Btn::Primary,
        Some(IconKind::Refresh),
        "Save and restart server",
    )
    .clicked()
    {
        app.save_and_restart_server();
        app.show_server_settings = false;
    }
}

fn draw_code_block(app: &mut EnifApp, ui: &mut Ui, rect: Rect) {
    let pal = p();
    let painter = ui.painter().clone();
    painter.rect(
        rect,
        CornerRadius::same(8),
        pal.input,
        Stroke::new(1.0, pal.line_soft),
        StrokeKind::Inside,
    );
    let strip_h = 38.0;
    let strip = Rect::from_min_size(rect.min, vec2(rect.width(), strip_h));
    painter.line_segment(
        [strip.left_bottom(), strip.right_bottom()],
        Stroke::new(1.0, pal.line_soft),
    );
    let snippet = build_client_snippet(app);
    place(
        ui,
        strip.shrink2(vec2(6.0, 5.0)),
        Layout::left_to_right(Align::Center),
        |ui| {
            segmented_h(
                ui,
                "snippet_lang",
                &mut app.snippet_lang,
                &[
                    (SnippetLang::Curl, "curl"),
                    (SnippetLang::Python, "Python"),
                    (SnippetLang::JavaScript, "TypeScript"),
                ],
                metrics::CONTROL_H_SM,
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                copy_button(ui, "snippet", &snippet, "Copy", Btn::Ghost);
            });
        },
    );

    let body = Rect::from_min_max(
        pos2(rect.left() + 12.0, strip.bottom() + 10.0),
        pos2(rect.right() - 6.0, rect.bottom() - 8.0),
    );
    let lang = match app.snippet_lang {
        SnippetLang::Curl => Lang::Shell,
        SnippetLang::Python => Lang::Python,
        SnippetLang::JavaScript => Lang::TypeScript,
    };
    place(ui, body, Layout::top_down(Align::Min), |ui| {
        let out = ScrollArea::vertical()
            .id_salt(("snippet_scroll", lang as u8))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let job = highlight(
                    &snippet,
                    lang,
                    mono_font(type_scale::CAPTION),
                    CODE_LINE_H,
                    body.width() - 4.0,
                );
                let galley = ui.painter().layout_job(job);
                let (r, _) = ui.allocate_exact_size(galley.size(), Sense::hover());
                ui.painter().galley(r.min, galley, pal.text);
            });
        scroll_fade(ui, &out, pal.input);
    });
}

pub fn build_client_snippet(app: &EnifApp) -> String {
    let endpoint = app.active_endpoint_v1();
    let model = app
        .slots
        .iter()
        .filter_map(|s| {
            app.local_models
                .iter()
                .find(|m| m.id == s.model_id && m.task(&s.preset) == "chat")
        })
        .chain(
            app.local_models
                .iter()
                .filter(|m| m.task(&app.config.preset_for(&m.id)) == "chat"),
        )
        .map(|m| m.id.as_str())
        .next()
        .unwrap_or("CHAT_MODEL_ID");
    let keyed = app.config.auth.require_api_key
        || app
            .config
            .server
            .api_key
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());

    match app.snippet_lang {
        SnippetLang::Curl => {
            let auth = if keyed {
                "  -H \"Authorization: Bearer $ENIF_API_KEY\" \\\n"
            } else {
                ""
            };
            format!(
                "curl {endpoint}/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n{auth}  -d '{{\n  \"model\": \"{model}\",\n  \"messages\": [\n    {{\"role\": \"user\", \"content\": \"Hello\"}}\n  ]\n}}'"
            )
        }
        SnippetLang::Python => {
            let api_key = if keyed {
                "os.environ[\"ENIF_API_KEY\"]"
            } else {
                "\"enif-local\""
            };
            format!(
                "import os\nfrom openai import OpenAI\n\nclient = OpenAI(\n    base_url=\"{endpoint}\",\n    api_key={api_key},\n)\nresp = client.chat.completions.create(\n    model=\"{model}\",\n    messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}],\n)\nprint(resp.choices[0].message.content)"
            )
        }
        SnippetLang::JavaScript => {
            let auth_hdr = if keyed {
                "\n    \"Authorization\": \"Bearer \" + process.env.ENIF_API_KEY,"
            } else {
                ""
            };
            format!(
                "const res = await fetch(\n  \"{endpoint}/chat/completions\",\n  {{\n    method: \"POST\",\n    headers: {{\n      \"Content-Type\": \"application/json\",{auth_hdr}\n    }},\n    body: JSON.stringify({{\n      model: \"{model}\",\n      messages: [{{ role: \"user\", content: \"Hello\" }}],\n    }}),\n  }},\n);\nconst data = await res.json();"
            )
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Live request inspector
// ─────────────────────────────────────────────────────────────────────────────

struct Col {
    title: &'static str,
    width: f32,
    right: bool,
}

const COLS: [Col; 7] = [
    Col {
        title: "Time",
        width: 68.0,
        right: false,
    },
    Col {
        title: "Status",
        width: 56.0,
        right: false,
    },
    Col {
        title: "Endpoint",
        width: 156.0,
        right: false,
    },
    Col {
        title: "Model",
        width: 0.0,
        right: false,
    },
    Col {
        title: "First token",
        width: 62.0,
        right: true,
    },
    Col {
        title: "Speed",
        width: 98.0,
        right: true,
    },
    Col {
        title: "Tokens",
        width: 86.0,
        right: true,
    },
];
const CELL_PAD: f32 = 10.0;

fn draw_inspector(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    let count = app.request_logs.len();
    let time = ui.input(|i| i.time);
    let mut clear = false;
    let filter_w = 230.0;
    ui.allocate_ui_with_layout(
        vec2(ui.available_width(), metrics::HEADER_H),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.label(semibold("Live requests", type_scale::TITLE - 1.0, pal.text));
            let (r, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
            status_dot(
                ui.painter(),
                r.center(),
                if app.server_running {
                    pal.green
                } else {
                    pal.text_4
                },
                app.server_running.then_some(time),
            );
            ui.label(regular(
                format!("{count} logged"),
                type_scale::LABEL,
                pal.text_3,
            ));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if button_sm(ui, Btn::Ghost, Some(IconKind::Trash), "Clear").clicked() {
                    clear = true;
                }
                text_field(
                    ui,
                    &mut app.log_filter,
                    "Filter by model or endpoint",
                    filter_w,
                    FieldOpts {
                        icon: Some(IconKind::Search),
                        height: Some(metrics::CONTROL_H_SM + 2.0),
                        ..Default::default()
                    },
                );
            });
        },
    );
    if clear {
        app.selected_log_id = None;
        app.send(BackendCommand::ClearRequestLogs);
    }
    ui.add_space(10.0);

    let filter = app.log_filter.trim().to_ascii_lowercase();
    let filtered: Vec<RequestLogEntry> = app
        .request_logs
        .iter()
        .filter(|e| {
            filter.is_empty()
                || e.model.to_ascii_lowercase().contains(&filter)
                || e.path.to_ascii_lowercase().contains(&filter)
        })
        .cloned()
        .collect();
    let selected = app
        .selected_log_id
        .and_then(|id| filtered.iter().find(|e| e.id == id))
        .or_else(|| filtered.first())
        .cloned();

    let body = Rect::from_min_max(ui.cursor().min, ui.max_rect().max);
    ui.advance_cursor_after_rect(body);

    if filtered.is_empty() {
        draw_inspector_empty(app, ui, body);
        return;
    }

    let show_detail = body.width() >= DETAIL_MIN_TOTAL_W && selected.is_some();
    let detail_w = if show_detail {
        body.width() * DETAIL_FRAC
    } else {
        0.0
    };
    let table = Rect::from_min_max(
        body.min,
        pos2(
            body.right() - if show_detail { detail_w + 18.0 } else { 0.0 },
            body.bottom(),
        ),
    );
    let max_tps = filtered
        .iter()
        .filter_map(|e| e.tokens_per_sec)
        .fold(0.0_f64, f64::max)
        .max(1.0);

    // Column geometry.
    let fixed: f32 = COLS.iter().map(|c| c.width).sum();
    let flex = (table.width() - fixed).max(90.0);
    let mut xs = Vec::with_capacity(COLS.len());
    let mut x = table.left();
    for c in &COLS {
        let w = if c.width == 0.0 { flex } else { c.width };
        xs.push((x, w));
        x += w;
    }

    // Header.
    let head = Rect::from_min_size(table.min, vec2(table.width(), 26.0));
    let painter = ui.painter().clone();
    painter.rect_filled(head, CornerRadius::same(5), pal.raised);
    for (c, &(cx, cw)) in COLS.iter().zip(&xs) {
        let (pos, align) = if c.right {
            (
                pos2(cx + cw - CELL_PAD, head.center().y),
                Align2::RIGHT_CENTER,
            )
        } else {
            (pos2(cx + CELL_PAD, head.center().y), Align2::LEFT_CENTER)
        };
        painter.text(
            pos,
            align,
            c.title,
            regular_font(type_scale::LABEL),
            pal.text_3,
        );
    }

    let rows = Rect::from_min_max(pos2(table.left(), head.bottom() + 2.0), table.max);
    let mut clicked: Option<uuid::Uuid> = None;
    place(ui, rows, Layout::top_down(Align::Min), |ui| {
        let out = ScrollArea::vertical()
            .id_salt("req_rows")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                for entry in &filtered {
                    let is_sel = selected.as_ref().is_some_and(|s| s.id == entry.id);
                    let (r, resp) =
                        ui.allocate_exact_size(vec2(table.width(), metrics::ROW_H), Sense::click());
                    let resp = resp.on_hover_text(format!("{}  ·  {}", entry.path, entry.model));
                    if resp.clicked() {
                        clicked = Some(entry.id);
                    }
                    let painter = ui.painter();
                    if is_sel {
                        painter.rect_filled(
                            r.shrink2(vec2(0.0, 1.0)),
                            CornerRadius::same(5),
                            alpha(pal.accent, 0.10),
                        );
                        painter.rect_filled(
                            Rect::from_min_size(
                                pos2(r.left(), r.center().y - 8.0),
                                vec2(2.5, 16.0),
                            ),
                            CornerRadius::same(1),
                            pal.accent,
                        );
                    } else if resp.hovered() {
                        painter.rect_filled(
                            r.shrink2(vec2(0.0, 1.0)),
                            CornerRadius::same(5),
                            alpha(pal.hover, 0.6),
                        );
                    }
                    painter.line_segment(
                        [
                            r.left_bottom() + vec2(6.0, -0.5),
                            r.right_bottom() + vec2(-6.0, -0.5),
                        ],
                        Stroke::new(1.0, pal.line_soft),
                    );
                    draw_row(app, ui, r, &xs, entry, max_tps);
                }
            });
        scroll_fade(ui, &out, pal.surface);
    });
    if let Some(id) = clicked {
        app.selected_log_id = Some(id);
    }

    if show_detail && let Some(entry) = selected {
        let sep_x = table.right() + 9.0;
        vline(&painter, sep_x, body.top(), body.bottom());
        let detail = Rect::from_min_max(pos2(sep_x + 10.0, body.top()), body.max);
        place(ui, detail, Layout::top_down(Align::Min), |ui| {
            draw_detail(ui, &entry);
        });
    }
}

fn draw_row(app: &EnifApp, ui: &Ui, r: Rect, xs: &[(f32, f32)], e: &RequestLogEntry, max_tps: f64) {
    let pal = p();
    let painter = ui.painter();
    let cy = r.center().y;
    let font = mono_font(type_scale::LABEL - 0.5);
    let left = |i: usize| pos2(xs[i].0 + CELL_PAD, cy);
    let right = |i: usize| pos2(xs[i].0 + xs[i].1 - CELL_PAD, cy);

    painter.text(
        left(0),
        Align2::LEFT_CENTER,
        e.timestamp
            .with_timezone(&chrono::Local)
            .format("%H:%M:%S")
            .to_string(),
        font.clone(),
        pal.text_3,
    );
    let status_col = if e.error.is_some() {
        pal.red
    } else if e.status < 300 {
        pal.green
    } else if e.status < 500 {
        pal.amber
    } else {
        pal.red
    };
    painter.circle_filled(left(1) + vec2(3.0, 0.0), 3.0, status_col);
    painter.text(
        left(1) + vec2(11.0, 0.0),
        Align2::LEFT_CENTER,
        e.status.to_string(),
        font.clone(),
        pal.text,
    );
    paint_text_fit(
        painter,
        left(2),
        Align2::LEFT_CENTER,
        e.path.strip_prefix("/v1/").unwrap_or(&e.path),
        font.clone(),
        pal.text,
        xs[2].1 - CELL_PAD * 2.0,
    );
    // Model with slot swatch.
    let mut mx = left(3);
    if let Some(i) = slot_index(app, &e.model) {
        painter.rect_filled(
            Rect::from_center_size(mx + vec2(3.0, 0.0), vec2(6.0, 6.0)),
            CornerRadius::same(2),
            slot_color(i),
        );
        mx.x += 13.0;
    }
    let display = app
        .local_models
        .iter()
        .find(|m| m.id == e.model)
        .map_or_else(
            || short_model_name(&e.model).to_string(),
            |m| m.display_name.clone(),
        );
    paint_text_fit(
        painter,
        mx,
        Align2::LEFT_CENTER,
        &display,
        regular_font(type_scale::LABEL),
        pal.text_2,
        xs[3].0 + xs[3].1 - CELL_PAD - mx.x,
    );
    painter.text(
        right(4),
        Align2::RIGHT_CENTER,
        e.ttft_ms.map_or("—".into(), |t| format!("{t} ms")),
        font.clone(),
        pal.text_2,
    );
    match e.tokens_per_sec {
        Some(t) => {
            let bar_w = 28.0;
            let rp = right(5);
            let g = painter.layout_no_wrap(format!("{t:.1}"), font.clone(), pal.text);
            painter.galley(
                pos2(rp.x - g.size().x, cy - g.size().y / 2.0),
                g.clone(),
                pal.text,
            );
            let br = Rect::from_min_size(
                pos2(rp.x - g.size().x - 8.0 - bar_w, cy - 2.0),
                vec2(bar_w, 4.0),
            );
            painter.rect_filled(br, CornerRadius::same(2), pal.line);
            painter.rect_filled(
                Rect::from_min_size(br.min, vec2(bar_w * (t / max_tps) as f32, 4.0)),
                CornerRadius::same(2),
                pal.accent,
            );
        }
        None => {
            painter.text(
                right(5),
                Align2::RIGHT_CENTER,
                "—",
                font.clone(),
                pal.text_3,
            );
        }
    }
    let toks = match (e.prompt_tokens, e.completion_tokens) {
        (Some(p_), Some(c)) => format!("{p_} → {c}"),
        (Some(p_), None) => format!("{p_} in"),
        (None, Some(c)) => format!("{c} out"),
        _ => format_ms(e.duration_ms),
    };
    painter.text(right(6), Align2::RIGHT_CENTER, toks, font, pal.text_2);
}

fn draw_detail(ui: &mut Ui, e: &RequestLogEntry) {
    let pal = p();
    ui.spacing_mut().item_spacing = vec2(6.0, 0.0);
    ui.horizontal(|ui| {
        tag(ui, &e.method, pal.accent, pal.accent_soft);
        ui.label(mono(&e.path, type_scale::LABEL, pal.text));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let (fg, bg) = if e.status < 300 {
                (pal.green, pal.green_soft)
            } else if e.status < 500 {
                (pal.amber, pal.amber_soft)
            } else {
                (pal.red, pal.red_soft)
            };
            tag(ui, &e.status.to_string(), fg, bg);
            if e.streaming {
                tag(ui, "SSE", pal.violet, pal.violet_soft);
            }
        });
    });
    ui.add_space(12.0);

    // Prefill vs decode latency bar.
    let w = ui.available_width();
    let (r, _) = ui.allocate_exact_size(vec2(w, 30.0), Sense::hover());
    let painter = ui.painter();
    let total = e.duration_ms.max(1);
    let (prefill, decode) = match e.ttft_ms {
        Some(t) => (t.min(total), total.saturating_sub(t)),
        None => (total, 0),
    };
    let bar = Rect::from_min_size(r.min, vec2(r.width(), 8.0));
    painter.rect_filled(bar, CornerRadius::same(4), pal.line_soft);
    let pw = (bar.width() * prefill as f32 / total as f32).max(4.0);
    painter.rect_filled(
        Rect::from_min_size(bar.min, vec2(pw, bar.height())),
        CornerRadius::same(4),
        pal.amber,
    );
    if decode > 0 {
        painter.rect_filled(
            Rect::from_min_max(pos2(bar.left() + pw + 2.0, bar.top()), bar.max),
            CornerRadius::same(4),
            pal.accent,
        );
    }
    let ly = bar.bottom() + 13.0;
    let lab = |x: f32, col: Color32, text: String, align: Align2| {
        if align == Align2::LEFT_CENTER {
            painter.rect_filled(
                Rect::from_center_size(pos2(x + 3.0, ly), vec2(6.0, 6.0)),
                CornerRadius::same(2),
                col,
            );
            painter.text(
                pos2(x + 11.0, ly),
                align,
                text,
                mono_font(type_scale::CAPTION),
                pal.text_2,
            );
        } else {
            painter.text(
                pos2(x, ly),
                align,
                text,
                mono_font(type_scale::CAPTION),
                pal.text,
            );
        }
    };
    lab(
        bar.left(),
        pal.amber,
        format!("Prefill {}", format_ms(prefill)),
        Align2::LEFT_CENTER,
    );
    if decode > 0 {
        lab(
            bar.left() + 128.0,
            pal.accent,
            format!("Decode {}", format_ms(decode)),
            Align2::LEFT_CENTER,
        );
    }
    lab(
        bar.right(),
        pal.text,
        format_ms(total),
        Align2::RIGHT_CENTER,
    );

    ui.add_space(10.0);
    let out = ScrollArea::vertical()
        .id_salt("req_detail")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            preview_block(ui, "Prompt", &e.request_preview, "(empty)");
            ui.add_space(8.0);
            preview_block(ui, "Response", &e.response_preview, "(no text output)");
            if let Some(err) = &e.error {
                ui.add_space(8.0);
                ui.label(semibold("ERROR", type_scale::OVERLINE, pal.red));
                ui.label(mono(err, type_scale::CAPTION, pal.red));
            }
        });
    scroll_fade(ui, &out, pal.surface);
}

fn preview_block(ui: &mut Ui, title: &str, text: &str, empty: &str) {
    let pal = p();
    ui.label(overline(title));
    let body = if text.is_empty() { empty } else { text };
    ui.add(
        eframe::egui::Label::new(
            RichText::new(body)
                .font(regular_font(type_scale::LABEL))
                .color(if text.is_empty() {
                    pal.text_3
                } else {
                    pal.text
                }),
        )
        .wrap(),
    );
}

fn draw_inspector_empty(app: &EnifApp, ui: &mut Ui, body: Rect) {
    let pal = p();
    let painter = ui.painter();
    painter.rect_stroke(
        body,
        CornerRadius::same(8),
        Stroke::new(1.0, pal.line),
        StrokeKind::Inside,
    );
    // The icon tile only appears when there is room for it.
    let with_tile = body.height() >= 120.0;
    let c = if with_tile {
        body.center()
    } else {
        body.center() - vec2(0.0, 12.0)
    };
    if with_tile {
        let tile = Rect::from_center_size(pos2(c.x, c.y - 34.0), vec2(36.0, 36.0));
        painter.rect_filled(tile, CornerRadius::same(9), pal.raised);
        draw_icon(painter, tile.center(), 16.0, IconKind::Activity, pal.text_2);
    }
    painter.text(
        pos2(c.x, c.y + 2.0),
        Align2::CENTER_CENTER,
        if app.server_running {
            "Listening for API traffic"
        } else {
            "Start the server to inspect API traffic"
        },
        semibold_font(type_scale::BODY),
        pal.text,
    );
    let endpoint = app.active_endpoint_v1();
    let routes = [
        ("POST", "/chat/completions"),
        ("POST", "/completions"),
        ("POST", "/embeddings"),
        ("GET", "/models"),
    ];
    let font = mono_font(type_scale::CAPTION);
    let parts: Vec<String> = routes.iter().map(|(m, r)| format!("{m} {r}")).collect();
    let line = parts.join("   ·   ");
    paint_text_fit(
        painter,
        pos2(c.x, c.y + 24.0),
        Align2::CENTER_CENTER,
        &format!("{endpoint}   {line}"),
        font,
        pal.text_3,
        body.width() - 32.0,
    );
}
