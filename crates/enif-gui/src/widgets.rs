//! Custom flagship UI primitives: vector icons, brand star emblem, pill toggle switches,
//! segmented controls, KPI tiles, sparkline area charts, and segmented VRAM bars.

use eframe::egui::{
    self, Align, Button, Color32, CornerRadius, Layout, Margin, Painter, Pos2, Rect, Response,
    RichText, Sense, Shape, Stroke, StrokeKind, Ui, Vec2, pos2, vec2,
};

use crate::theme::{Palette, mono, semibold};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IconKind {
    Server,
    Models,
    Hardware,
    Playground,
    Download,
    Zap,
    Layers,
    Gauge,
}

/// Paints the custom geometric Enif brand mark (Epsilon Pegasi 4-point beacon star + orbital ring).
pub fn draw_enif_emblem(painter: &Painter, center: Pos2, radius: f32, active: bool) {
    let star_col = if active {
        Palette::BRAND_GOLD
    } else {
        Palette::TEXT_SECONDARY
    };
    let ring_col = if active {
        Palette::ACCENT
    } else {
        Palette::BORDER_HIGHLIGHT
    };

    if active {
        // Soft ambient glow halo behind the beacon star when server is online.
        painter.circle_filled(
            center,
            radius * 1.25,
            Color32::from_rgba_unmultiplied(56, 189, 248, 22),
        );
    }

    painter.circle_stroke(center, radius * 0.92, Stroke::new(1.3, ring_col));

    // Crisp 4-point star diamond.
    let outer = radius * 0.78;
    let inner = radius * 0.24;
    let pts = vec![
        center + vec2(0.0, -outer),
        center + vec2(inner, -inner),
        center + vec2(outer, 0.0),
        center + vec2(inner, inner),
        center + vec2(0.0, outer),
        center + vec2(-inner, inner),
        center + vec2(-outer, 0.0),
        center + vec2(-inner, -inner),
    ];
    painter.add(Shape::convex_polygon(pts, star_col, Stroke::NONE));
}

/// Crisp custom-drawn 15x15 vector icons so navigation and cards have crisp visual anchors.
pub fn draw_icon(painter: &Painter, center: Pos2, size: f32, kind: IconKind, color: Color32) {
    let r = size * 0.5;
    let stroke = Stroke::new(1.35, color);

    match kind {
        IconKind::Server => {
            // Dual server rack units with status LEDs.
            let top = Rect::from_min_max(
                center + vec2(-r, -r * 0.85),
                center + vec2(r, -r * 0.12),
            );
            let bot = Rect::from_min_max(
                center + vec2(-r, r * 0.12),
                center + vec2(r, r * 0.85),
            );
            painter.rect_stroke(top, CornerRadius::same(2), stroke, StrokeKind::Inside);
            painter.rect_stroke(bot, CornerRadius::same(2), stroke, StrokeKind::Inside);
            painter.circle_filled(top.left_center() + vec2(3.5, 0.0), 1.3, color);
            painter.circle_filled(bot.left_center() + vec2(3.5, 0.0), 1.3, color);
            painter.line_segment(
                [
                    top.right_center() + vec2(-6.0, 0.0),
                    top.right_center() + vec2(-2.5, 0.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    bot.right_center() + vec2(-6.0, 0.0),
                    bot.right_center() + vec2(-2.5, 0.0),
                ],
                stroke,
            );
        }
        IconKind::Models => {
            // Stacked layers / cube wireframe.
            let top = [
                center + vec2(0.0, -r * 0.9),
                center + vec2(r * 0.9, -r * 0.35),
                center + vec2(0.0, r * 0.15),
                center + vec2(-r * 0.9, -r * 0.35),
            ];
            painter.add(Shape::closed_line(top.to_vec(), stroke));
            painter.line_segment(
                [
                    center + vec2(-r * 0.9, r * 0.12),
                    center + vec2(0.0, r * 0.62),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    center + vec2(0.0, r * 0.62),
                    center + vec2(r * 0.9, r * 0.12),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    center + vec2(-r * 0.9, r * 0.52),
                    center + vec2(0.0, r * 0.98),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    center + vec2(0.0, r * 0.98),
                    center + vec2(r * 0.9, r * 0.52),
                ],
                stroke,
            );
        }
        IconKind::Hardware => {
            // Microchip die + pins.
            let die = Rect::from_center_size(center, vec2(size * 0.62, size * 0.62));
            painter.rect_stroke(die, CornerRadius::same(2), stroke, StrokeKind::Inside);
            let core = Rect::from_center_size(center, vec2(size * 0.24, size * 0.24));
            painter.rect_filled(core, CornerRadius::same(1), color);
            for offset in [-0.2, 0.2] {
                let d = size * offset;
                painter.line_segment(
                    [pos2(center.x + d, die.top()), pos2(center.x + d, center.y - r)],
                    stroke,
                );
                painter.line_segment(
                    [pos2(center.x + d, die.bottom()), pos2(center.x + d, center.y + r)],
                    stroke,
                );
                painter.line_segment(
                    [pos2(die.left(), center.y + d), pos2(center.x - r, center.y + d)],
                    stroke,
                );
                painter.line_segment(
                    [pos2(die.right(), center.y + d), pos2(center.x + r, center.y + d)],
                    stroke,
                );
            }
        }
        IconKind::Playground => {
            // Terminal prompt `>_`.
            let box_r = Rect::from_center_size(center, vec2(size * 0.96, size * 0.82));
            painter.rect_stroke(box_r, CornerRadius::same(2), stroke, StrokeKind::Inside);
            painter.line_segment(
                [
                    center + vec2(-r * 0.48, -r * 0.25),
                    center + vec2(-r * 0.12, 0.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    center + vec2(-r * 0.12, 0.0),
                    center + vec2(-r * 0.48, r * 0.25),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    center + vec2(r * 0.06, r * 0.22),
                    center + vec2(r * 0.48, r * 0.22),
                ],
                stroke,
            );
        }
        IconKind::Download => {
            painter.line_segment(
                [center + vec2(0.0, -r * 0.8), center + vec2(0.0, r * 0.35)],
                stroke,
            );
            painter.line_segment(
                [center + vec2(-r * 0.42, -r * 0.05), center + vec2(0.0, r * 0.4)],
                stroke,
            );
            painter.line_segment(
                [center + vec2(r * 0.42, -r * 0.05), center + vec2(0.0, r * 0.4)],
                stroke,
            );
            painter.line_segment(
                [center + vec2(-r * 0.72, r * 0.75), center + vec2(r * 0.72, r * 0.75)],
                stroke,
            );
        }
        IconKind::Zap => {
            let pts = vec![
                center + vec2(r * 0.1, -r * 0.92),
                center + vec2(-r * 0.52, r * 0.08),
                center + vec2(0.0, r * 0.08),
                center + vec2(-r * 0.1, r * 0.92),
                center + vec2(r * 0.52, -r * 0.08),
                center + vec2(0.0, -r * 0.08),
            ];
            painter.add(Shape::closed_line(pts, stroke));
        }
        IconKind::Layers => {
            let r1 = Rect::from_center_size(center + vec2(0.0, -r * 0.35), vec2(size * 0.85, 3.0));
            let r2 = Rect::from_center_size(center + vec2(0.0, r * 0.35), vec2(size * 0.85, 3.0));
            painter.rect_filled(r1, CornerRadius::same(2), color);
            painter.rect_filled(r2, CornerRadius::same(2), color.linear_multiply(0.65));
        }
        IconKind::Gauge => {
            // Semicircle arc + needle.
            let steps = 12;
            let mut pts = Vec::with_capacity(steps + 1);
            for i in 0..=steps {
                let t = std::f32::consts::PI * (1.0 + i as f32 / steps as f32);
                pts.push(center + vec2(t.cos() * r * 0.82, t.sin() * r * 0.82 + r * 0.25));
            }
            painter.add(Shape::line(pts, stroke));
            painter.line_segment(
                [
                    center + vec2(0.0, r * 0.25),
                    center + vec2(r * 0.42, -r * 0.25),
                ],
                stroke,
            );
            painter.circle_filled(center + vec2(0.0, r * 0.25), 1.8, color);
        }
    }
}

/// Elevated workstation card with subtle 1px top highlight hairline.
pub fn section_card<R>(
    ui: &mut Ui,
    min_height: Option<f32>,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<R> {
    let resp = egui::Frame::NONE
        .fill(Palette::BG_SURFACE)
        .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            if let Some(h) = min_height {
                ui.set_min_height((h - 28.0).max(0.0));
            }
            add_contents(ui)
        });

    // Subtle specular top edge sheen for tactile depth.
    let rect = resp.response.rect;
    ui.painter().line_segment(
        [
            pos2(rect.left() + 10.0, rect.top() + 1.0),
            pos2(rect.right() - 10.0, rect.top() + 1.0),
        ],
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 13)),
    );
    resp
}

/// Modern smooth pill toggle switch (replaces raw egui checkboxes).
pub fn pill_toggle(ui: &mut Ui, on: &mut bool, label: &str) -> Response {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 7.0;
        let desired = vec2(32.0, 18.0);
        let (rect, mut resp) = ui.allocate_exact_size(desired, Sense::click());
        if resp.clicked() {
            *on = !*on;
            resp.mark_changed();
        }
        let how_on = ui.ctx().animate_bool_responsive(resp.id, *on);
        let track_bg = if *on {
            Palette::ACCENT_SOLID
        } else if resp.hovered() {
            Palette::BG_HOVER
        } else {
            Palette::BG_INPUT
        };
        let track_stroke = if *on {
            Stroke::new(1.0, Palette::ACCENT)
        } else {
            Stroke::new(1.0, Palette::BORDER_HIGHLIGHT)
        };
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(9), track_bg);
        p.rect_stroke(rect, CornerRadius::same(9), track_stroke, StrokeKind::Inside);

        let r = rect.height() * 0.5 - 2.5;
        let x = egui::lerp((rect.left() + r + 2.5)..=(rect.right() - r - 2.5), how_on);
        p.circle_filled(
            pos2(x, rect.center().y),
            r,
            if *on {
                Color32::WHITE
            } else {
                Palette::TEXT_SECONDARY
            },
        );

        if !label.is_empty() {
            let lbl = ui.add(
                egui::Label::new(
                    RichText::new(label)
                        .color(if *on {
                            Palette::TEXT_PRIMARY
                        } else {
                            Palette::TEXT_SECONDARY
                        })
                        .size(12.5),
                )
                .sense(Sense::click()),
            );
            if lbl.clicked() {
                *on = !*on;
                resp.mark_changed();
            }
        }
        resp
    })
    .inner
}

/// Segmented control bar (recessed pill container with crisp active segment).
pub fn segmented_control<T: Copy + PartialEq>(
    ui: &mut Ui,
    current: &mut T,
    options: &[(T, &str)],
) -> bool {
    let mut changed = false;
    egui::Frame::NONE
        .fill(Palette::BG_INPUT)
        .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::same(2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for &(val, label) in options {
                    let active = *current == val;
                    let fill = if active {
                        Palette::BG_HOVER
                    } else {
                        Color32::TRANSPARENT
                    };
                    let stroke = if active {
                        Stroke::new(1.0, Palette::BORDER_HIGHLIGHT)
                    } else {
                        Stroke::NONE
                    };
                    let fg = if active {
                        Palette::TEXT_PRIMARY
                    } else {
                        Palette::TEXT_SECONDARY
                    };
                    if ui
                        .add(
                            Button::new(semibold(label, 11.5, fg))
                                .fill(fill)
                                .stroke(stroke)
                                .corner_radius(CornerRadius::same(5))
                                .min_size(vec2(0.0, 22.0)),
                        )
                        .clicked()
                        && !active
                    {
                        *current = val;
                        changed = true;
                    }
                }
            });
        });
    changed
}

/// Primary sky-blue action CTA button.
pub fn primary_button(ui: &mut Ui, label: &str, min_size: Vec2) -> Response {
    ui.add(
        Button::new(semibold(label, 12.5, Color32::WHITE))
            .fill(Palette::ACCENT_SOLID)
            .stroke(Stroke::new(1.0, Palette::ACCENT))
            .corner_radius(CornerRadius::same(7))
            .min_size(min_size),
    )
}

/// Subtle ghost/secondary button.
pub fn subtle_button(ui: &mut Ui, label: &str) -> Response {
    ui.add(
        Button::new(semibold(label, 11.5, Palette::TEXT_PRIMARY))
            .fill(Palette::BG_ELEVATED)
            .stroke(Stroke::new(1.0, Palette::BORDER))
            .corner_radius(CornerRadius::same(6)),
    )
}

/// KPI Hero Tile for the Local Server summary strip.
#[allow(clippy::too_many_arguments)]
pub fn kpi_tile(
    ui: &mut Ui,
    width: f32,
    icon: IconKind,
    title: &str,
    big_value: &str,
    subtitle: &str,
    accent: Color32,
    extra: impl FnOnce(&mut Ui),
) {
    ui.allocate_ui_with_layout(vec2(width, 86.0), Layout::top_down(Align::Min), |ui| {
        let resp = egui::Frame::NONE
            .fill(Palette::BG_SURFACE)
            .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.set_width((width - 24.0).max(80.0));
                ui.set_min_height(66.0);
                ui.horizontal(|ui| {
                    let (icon_rect, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
                    draw_icon(ui.painter(), icon_rect.center(), 13.0, icon, accent);
                    ui.label(semibold(title, 11.0, Palette::TEXT_MUTED));
                });
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    ui.label(semibold(big_value, 18.0, Palette::TEXT_PRIMARY));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        extra(ui);
                    });
                });
                ui.add_space(2.0);
                ui.label(mono(subtitle, 10.5, Palette::TEXT_SECONDARY));
            });

        let r = resp.response.rect;
        // Subtle colored top-left accent bar for instant 1-second scan.
        ui.painter().line_segment(
            [pos2(r.left() + 12.0, r.top() + 1.0), pos2(r.left() + 56.0, r.top() + 1.0)],
            Stroke::new(2.0, accent),
        );
    });
}

/// Smooth anti-aliased throughput sparkline with soft translucent area fill.
pub fn sparkline(ui: &mut Ui, values: &[f64], color: Color32, size: Vec2) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter();

    // Subtle baseline
    p.line_segment(
        [pos2(rect.left(), rect.bottom() - 1.0), pos2(rect.right(), rect.bottom() - 1.0)],
        Stroke::new(1.0, Palette::BORDER_SUBTLE),
    );

    if values.len() < 2 {
        return;
    }

    let min_v = values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .min(0.0);
    let max_v = values
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(min_v + 1.0);
    let span = (max_v - min_v).max(1.0);

    let step = rect.width() / (values.len() - 1) as f32;
    let mut pts = Vec::with_capacity(values.len());
    for (i, &v) in values.iter().enumerate() {
        let norm = ((v - min_v) / span) as f32;
        let x = rect.left() + i as f32 * step;
        let y = rect.bottom() - 2.0 - norm * (rect.height() - 5.0);
        pts.push(pos2(x, y));
    }

    // Translucent vertical ribbons under the sparkline curve.
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 32);
    for w in pts.windows(2) {
        let quad = vec![
            w[0],
            w[1],
            pos2(w[1].x, rect.bottom() - 1.0),
            pos2(w[0].x, rect.bottom() - 1.0),
        ];
        p.add(Shape::convex_polygon(quad, fill, Stroke::NONE));
    }

    p.add(Shape::line(pts.clone(), Stroke::new(1.75, color)));
    if let Some(&last) = pts.last() {
        p.circle_filled(last, 2.6, color);
    }
}

/// Multi-segment VRAM / Memory allocation bar (e.g. Slot 1 + Slot 2 + Free headroom).
pub fn segmented_memory_bar(
    ui: &mut Ui,
    segments: &[(u64, Color32, &str)],
    total_bytes: u64,
    height: f32,
) {
    let w = ui.available_width().max(80.0);
    let (rect, _) = ui.allocate_exact_size(vec2(w, height), Sense::hover());
    let p = ui.painter();

    p.rect_filled(rect, CornerRadius::same(4), Palette::BG_INPUT);
    p.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Palette::BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    if total_bytes == 0 {
        return;
    }

    let inner = rect.shrink(1.0);
    let mut cursor_x = inner.left();
    for &(bytes, col, _label) in segments {
        if bytes == 0 || cursor_x >= inner.right() {
            continue;
        }
        let frac = (bytes as f64 / total_bytes as f64).clamp(0.0, 1.0) as f32;
        let seg_w = (inner.width() * frac)
            .max(3.0)
            .min(inner.right() - cursor_x);
        let seg_rect = Rect::from_min_size(pos2(cursor_x, inner.top()), vec2(seg_w, inner.height()));
        p.rect_filled(seg_rect, CornerRadius::same(3), col);
        cursor_x += seg_w + 1.5;
    }
}
