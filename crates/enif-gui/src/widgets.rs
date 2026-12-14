//! Bespoke painted controls and primitives for Enif.
//!
//! Every interactive control here is drawn with `egui::Painter` so that hover, press, focus and
//! disabled states are consistent across the app (no default egui widget chrome).

use std::f32::consts::{PI, TAU};

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, CursorIcon, Frame, Galley, Id, Layout, Margin,
    Mesh, Painter, Pos2, Rect, Response, RichText, Sense, Shape, Stroke, StrokeKind, TextEdit, Ui,
    UiBuilder, Vec2, pos2, vec2,
};
use std::sync::Arc;

use crate::theme::{
    alpha, metrics, mono_font, p, regular_font, semibold, semibold_font, type_scale,
};

/// How long the inline "Copied" confirmation stays visible (seconds).
const COPY_FEEDBACK_SECS: f64 = 1.6;
/// Animation time for control state transitions (seconds).
const ANIM_SECS: f32 = 0.14;
/// Vector icon stroke width.
const ICON_STROKE: f32 = 1.4;

// ─────────────────────────────────────────────────────────────────────────────
// Icons
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IconKind {
    Server,
    Models,
    Hardware,
    Playground,
    Download,
    Zap,
    Copy,
    Check,
    ChevronDown,
    Search,
    Play,
    Stop,
    Pause,
    Sun,
    Moon,
    Plus,
    Minus,
    Close,
    Folder,
    FilePlus,
    Refresh,
    Sliders,
    Key,
    Eject,
    Heart,
    Activity,
    Warning,
    Send,
    Trash,
    Eye,
    EyeOff,
}

/// Crisp vector icons (stroke style, optically centered on `center`).
pub fn draw_icon(painter: &Painter, center: Pos2, size: f32, kind: IconKind, color: Color32) {
    let r = size * 0.5;
    let c = center;
    let s = Stroke::new(ICON_STROKE, color);
    let line = |a: Vec2, b: Vec2| painter.line_segment([c + a * r, c + b * r], s);
    let poly = |pts: &[(f32, f32)], closed: bool| {
        let v: Vec<Pos2> = pts.iter().map(|&(x, y)| c + vec2(x, y) * r).collect();
        if closed {
            painter.add(Shape::closed_line(v, s));
        } else {
            painter.add(Shape::line(v, s));
        }
    };
    let rrect = |min: (f32, f32), max: (f32, f32), radius: u8| {
        painter.rect_stroke(
            Rect::from_min_max(c + vec2(min.0, min.1) * r, c + vec2(max.0, max.1) * r),
            CornerRadius::same(radius),
            s,
            StrokeKind::Middle,
        );
    };
    let arc = |center: Pos2, radius: f32, a0: f32, a1: f32| {
        let steps = 24;
        let pts: Vec<Pos2> = (0..=steps)
            .map(|i| {
                let t = a0 + (a1 - a0) * i as f32 / steps as f32;
                center + vec2(t.cos(), t.sin()) * radius
            })
            .collect();
        painter.add(Shape::line(pts, s));
    };

    match kind {
        IconKind::Server => {
            rrect((-0.9, -0.82), (0.9, -0.1), 2);
            rrect((-0.9, 0.1), (0.9, 0.82), 2);
            painter.circle_filled(c + vec2(-0.55, -0.46) * r, 1.2, color);
            painter.circle_filled(c + vec2(-0.55, 0.46) * r, 1.2, color);
            line(vec2(0.15, -0.46), vec2(0.6, -0.46));
            line(vec2(0.15, 0.46), vec2(0.6, 0.46));
        }
        IconKind::Models => {
            poly(
                &[(0.0, -0.9), (0.9, -0.42), (0.0, 0.06), (-0.9, -0.42)],
                true,
            );
            poly(&[(-0.9, 0.05), (0.0, 0.52), (0.9, 0.05)], false);
            poly(&[(-0.9, 0.48), (0.0, 0.95), (0.9, 0.48)], false);
        }
        IconKind::Hardware => {
            rrect((-0.6, -0.6), (0.6, 0.6), 2);
            painter.rect_filled(
                Rect::from_center_size(c, vec2(r * 0.5, r * 0.5)),
                CornerRadius::same(1),
                color,
            );
            for d in [-0.3, 0.3] {
                line(vec2(d, -0.6), vec2(d, -0.95));
                line(vec2(d, 0.6), vec2(d, 0.95));
                line(vec2(-0.6, d), vec2(-0.95, d));
                line(vec2(0.6, d), vec2(0.95, d));
            }
        }
        IconKind::Playground => {
            rrect((-0.95, -0.8), (0.95, 0.8), 2);
            poly(&[(-0.5, -0.3), (-0.15, 0.0), (-0.5, 0.3)], false);
            line(vec2(0.05, 0.32), vec2(0.5, 0.32));
        }
        IconKind::Download => {
            line(vec2(0.0, -0.9), vec2(0.0, 0.35));
            poly(&[(-0.45, -0.1), (0.0, 0.38), (0.45, -0.1)], false);
            poly(
                &[(-0.85, 0.45), (-0.85, 0.85), (0.85, 0.85), (0.85, 0.45)],
                false,
            );
        }
        IconKind::Zap => {
            poly(
                &[
                    (0.15, -0.95),
                    (-0.55, 0.12),
                    (-0.02, 0.12),
                    (-0.15, 0.95),
                    (0.55, -0.12),
                    (0.02, -0.12),
                ],
                true,
            );
        }
        IconKind::Copy => {
            rrect((-0.35, -0.85), (0.85, 0.35), 2);
            poly(
                &[
                    (-0.4, -0.35),
                    (-0.85, -0.35),
                    (-0.85, 0.85),
                    (0.35, 0.85),
                    (0.35, 0.4),
                ],
                false,
            );
        }
        IconKind::Check => {
            poly(&[(-0.75, 0.02), (-0.25, 0.52), (0.8, -0.55)], false);
        }
        IconKind::ChevronDown => {
            poly(&[(-0.55, -0.22), (0.0, 0.32), (0.55, -0.22)], false);
        }
        IconKind::Search => {
            painter.circle_stroke(c + vec2(-0.15, -0.15) * r, r * 0.6, s);
            line(vec2(0.3, 0.3), vec2(0.85, 0.85));
        }
        IconKind::Play => {
            let pts = vec![
                c + vec2(-0.45, -0.7) * r,
                c + vec2(0.75, 0.0) * r,
                c + vec2(-0.45, 0.7) * r,
            ];
            painter.add(Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        IconKind::Stop => {
            painter.rect_filled(
                Rect::from_center_size(c, vec2(r * 1.3, r * 1.3)),
                CornerRadius::same(1),
                color,
            );
        }
        IconKind::Pause => {
            for x in [-0.35, 0.35] {
                painter.rect_filled(
                    Rect::from_center_size(c + vec2(x, 0.0) * r, vec2(r * 0.34, r * 1.4)),
                    CornerRadius::same(1),
                    color,
                );
            }
        }
        IconKind::Sun => {
            painter.circle_stroke(c, r * 0.4, s);
            for i in 0..8 {
                let a = i as f32 * TAU / 8.0;
                let d = vec2(a.cos(), a.sin());
                painter.line_segment([c + d * r * 0.66, c + d * r * 0.92], s);
            }
        }
        IconKind::Moon => {
            // Crescent = arc of the outer disc outside the cut-out disc + arc of the cut-out
            // disc inside the outer disc.
            let ro = r * 0.82;
            let d = vec2(0.42, -0.34) * r;
            let rc = r * 0.7;
            let cc = c + d;
            let base = d.angle();
            let steps = 64;
            let outer: Vec<Pos2> = (0..=steps)
                .map(|i| base + TAU * i as f32 / steps as f32)
                .map(|t| c + vec2(t.cos(), t.sin()) * ro)
                .filter(|q| (*q - cc).length() > rc)
                .collect();
            let mut inner: Vec<Pos2> = (0..=steps)
                .map(|i| base + TAU * i as f32 / steps as f32)
                .map(|t| cc + vec2(t.cos(), t.sin()) * rc)
                .filter(|q| (*q - c).length() < ro)
                .collect();
            if let (Some(last), Some(first)) = (outer.last(), inner.first())
                && let Some(end) = inner.last()
                && (*last - *first).length() > (*last - *end).length()
            {
                inner.reverse();
            }
            let mut pts = outer;
            pts.extend(inner);
            if pts.len() > 2 {
                painter.add(Shape::closed_line(pts, s));
            }
        }
        IconKind::Plus => {
            line(vec2(-0.7, 0.0), vec2(0.7, 0.0));
            line(vec2(0.0, -0.7), vec2(0.0, 0.7));
        }
        IconKind::Minus => {
            line(vec2(-0.7, 0.0), vec2(0.7, 0.0));
        }
        IconKind::Close => {
            line(vec2(-0.6, -0.6), vec2(0.6, 0.6));
            line(vec2(0.6, -0.6), vec2(-0.6, 0.6));
        }
        IconKind::Folder => {
            poly(
                &[
                    (-0.9, -0.65),
                    (-0.3, -0.65),
                    (-0.1, -0.4),
                    (0.9, -0.4),
                    (0.9, 0.75),
                    (-0.9, 0.75),
                ],
                true,
            );
        }
        IconKind::FilePlus => {
            poly(
                &[
                    (-0.7, -0.9),
                    (0.25, -0.9),
                    (0.7, -0.45),
                    (0.7, 0.9),
                    (-0.7, 0.9),
                ],
                true,
            );
            line(vec2(0.0, -0.05), vec2(0.0, 0.55));
            line(vec2(-0.3, 0.25), vec2(0.3, 0.25));
        }
        IconKind::Refresh => {
            arc(c, r * 0.72, -0.35 * PI, 1.35 * PI);
            let tip = c + vec2((-0.35 * PI).cos(), (-0.35 * PI).sin()) * r * 0.72;
            painter.line_segment([tip, tip + vec2(-0.45, -0.05) * r], s);
            painter.line_segment([tip, tip + vec2(0.05, 0.45) * r], s);
        }
        IconKind::Sliders => {
            for (y, knob) in [(-0.55, 0.35), (0.0, -0.35), (0.55, 0.15)] {
                line(vec2(-0.9, y), vec2(0.9, y));
                painter.circle(c + vec2(knob, y) * r, r * 0.2, p().surface, s);
            }
        }
        IconKind::Key => {
            painter.circle_stroke(c + vec2(-0.45, 0.0) * r, r * 0.38, s);
            line(vec2(-0.07, 0.0), vec2(0.9, 0.0));
            line(vec2(0.6, 0.0), vec2(0.6, 0.35));
            line(vec2(0.85, 0.0), vec2(0.85, 0.28));
        }
        IconKind::Eject => {
            poly(&[(-0.7, 0.15), (0.0, -0.7), (0.7, 0.15)], true);
            line(vec2(-0.7, 0.6), vec2(0.7, 0.6));
        }
        IconKind::Heart => {
            let pts: Vec<Pos2> = (0..40)
                .map(|i| {
                    let t = TAU * i as f32 / 40.0;
                    let x = 16.0 * t.sin().powi(3);
                    let y = 13.0 * t.cos()
                        - 5.0 * (2.0 * t).cos()
                        - 2.0 * (3.0 * t).cos()
                        - (4.0 * t).cos();
                    c + vec2(x / 17.0, -y / 17.0 + 0.05) * r * 0.95
                })
                .collect();
            painter.add(Shape::closed_line(pts, s));
        }
        IconKind::Activity => {
            poly(
                &[
                    (-0.95, 0.05),
                    (-0.5, 0.05),
                    (-0.25, -0.65),
                    (0.15, 0.7),
                    (0.4, 0.05),
                    (0.95, 0.05),
                ],
                false,
            );
        }
        IconKind::Warning => {
            poly(&[(0.0, -0.85), (0.92, 0.75), (-0.92, 0.75)], true);
            line(vec2(0.0, -0.25), vec2(0.0, 0.2));
            painter.circle_filled(c + vec2(0.0, 0.48) * r, 1.1, color);
        }
        IconKind::Send => {
            poly(
                &[(-0.85, -0.75), (0.9, 0.0), (-0.85, 0.75), (-0.5, 0.0)],
                true,
            );
            line(vec2(-0.5, 0.0), vec2(0.3, 0.0));
        }
        IconKind::Trash => {
            line(vec2(-0.85, -0.55), vec2(0.85, -0.55));
            poly(
                &[(-0.3, -0.55), (-0.3, -0.85), (0.3, -0.85), (0.3, -0.55)],
                false,
            );
            poly(
                &[(-0.65, -0.55), (-0.5, 0.88), (0.5, 0.88), (0.65, -0.55)],
                false,
            );
        }
        IconKind::Eye | IconKind::EyeOff => {
            let top: Vec<Pos2> = (0..=20)
                .map(|i| {
                    let t = i as f32 / 20.0;
                    c + vec2(-0.95 + 1.9 * t, -(t * PI).sin() * 0.6) * r
                })
                .collect();
            let bot: Vec<Pos2> = top.iter().map(|q| pos2(q.x, 2.0 * c.y - q.y)).collect();
            painter.add(Shape::line(top, s));
            painter.add(Shape::line(bot, s));
            painter.circle_stroke(c, r * 0.28, s);
            if kind == IconKind::EyeOff {
                line(vec2(-0.8, -0.8), vec2(0.8, 0.8));
            }
        }
    }
}

/// The Enif brand mark (`assets/logo.svg`): the bright star Enif joined by a constellation line
/// to two neighbouring stars. Fits a box of `2 * radius` around `center`.
pub fn draw_enif_emblem(painter: &Painter, center: Pos2, radius: f32, live: bool) {
    // Logo geometry in its own units: Enif at the origin, neighbours up and to the right.
    const NEAR: Vec2 = vec2(56.0, -70.0);
    const FAR: Vec2 = vec2(106.0, -28.0);
    const SPAN: f32 = 156.0;
    const OFFSET: Vec2 = vec2(-48.0, 35.0);
    let pal = p();
    let unit = radius * 2.0 / SPAN;
    let star_at = center + OFFSET * unit;
    let near = star_at + NEAR * unit;
    let far = star_at + FAR * unit;
    let (star, line, node) = if live {
        (pal.gold, alpha(pal.text_2, 0.85), pal.text)
    } else {
        (pal.text_3, pal.line_strong, pal.text_3)
    };
    let width = (unit * 8.0).max(1.2);
    painter.line_segment([star_at, near], Stroke::new(width, line));
    painter.line_segment([near, far], Stroke::new(width, line));
    painter.circle_filled(near, (unit * 13.5).max(1.6), node);
    painter.circle_filled(far, (unit * 10.5).max(1.3), alpha(node, 0.8));
    if live {
        painter.circle_filled(star_at, unit * 40.0, alpha(pal.gold, 0.14));
    }
    let o = unit * 50.0;
    let i = unit * 6.0;
    let pts = vec![
        star_at + vec2(0.0, -o),
        star_at + vec2(i, -i),
        star_at + vec2(o, 0.0),
        star_at + vec2(i, i),
        star_at + vec2(0.0, o),
        star_at + vec2(-i, i),
        star_at + vec2(-o, 0.0),
        star_at + vec2(-i, -i),
    ];
    painter.add(Shape::convex_polygon(pts, star, Stroke::NONE));
}

// ─────────────────────────────────────────────────────────────────────────────
// Layout helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Creates a child `Ui` confined to `rect` and reserves that space in the parent.
pub fn place<R>(
    ui: &mut Ui,
    rect: Rect,
    layout: Layout,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> R {
    let mut child = ui.new_child(UiBuilder::new().max_rect(rect).layout(layout));
    let r = add_contents(&mut child);
    // Only advance when the placed rect extends below the cursor; overlays placed inside an
    // already-allocated region must not pull the cursor back up.
    if rect.bottom() > ui.cursor().min.y {
        ui.advance_cursor_after_rect(rect);
    } else {
        ui.expand_to_include_rect(rect);
    }
    r
}

/// Paints a soft fade at the bottom edge of a scroll viewport when more content follows.
pub fn scroll_fade<R>(ui: &Ui, out: &egui::scroll_area::ScrollAreaOutput<R>, bg: Color32) {
    let more = out.content_size.y - out.state.clamped_offset().y > out.inner_rect.height() + 1.0;
    if !more {
        return;
    }
    let r = out.inner_rect;
    let fade_h = 22.0_f32.min(r.height() / 3.0);
    let band = Rect::from_min_max(pos2(r.left(), r.bottom() - fade_h), r.max);
    let mut mesh = Mesh::default();
    mesh.colored_vertex(band.left_top(), Color32::TRANSPARENT);
    mesh.colored_vertex(band.right_top(), Color32::TRANSPARENT);
    mesh.colored_vertex(band.left_bottom(), bg);
    mesh.colored_vertex(band.right_bottom(), bg);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(1, 3, 2);
    ui.painter().add(Shape::mesh(mesh));
}

/// Paints the standard panel surface (fill + hairline border).
pub fn paint_panel(painter: &Painter, rect: Rect) {
    let pal = p();
    painter.rect(
        rect,
        CornerRadius::same(metrics::PANEL_RADIUS),
        pal.surface,
        Stroke::new(1.0, pal.line),
        StrokeKind::Inside,
    );
}

/// Panel with explicit rect: paints the surface and runs `add_contents` in the padded interior.
pub fn panel_at<R>(ui: &mut Ui, rect: Rect, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    paint_panel(ui.painter(), rect);
    let inner = rect.shrink(metrics::PANEL_PAD);
    place(ui, inner, Layout::top_down(Align::Min), |ui| {
        ui.set_clip_rect(rect.shrink(1.0));
        add_contents(ui)
    })
}

/// Horizontal hairline across the current `Ui` width.
pub fn hairline(ui: &mut Ui) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(vec2(w, 1.0), Sense::hover());
    ui.painter().line_segment(
        [rect.left_center(), rect.right_center()],
        Stroke::new(1.0, p().line_soft),
    );
}

pub fn vline(painter: &Painter, x: f32, y0: f32, y1: f32) {
    painter.line_segment([pos2(x, y0), pos2(x, y1)], Stroke::new(1.0, p().line_soft));
}

/// Panel title row with an optional muted subtitle and right-aligned actions.
pub fn panel_header(
    ui: &mut Ui,
    title: &str,
    subtitle: Option<&str>,
    actions: impl FnOnce(&mut Ui),
) {
    let pal = p();
    ui.allocate_ui_with_layout(
        vec2(ui.available_width(), metrics::HEADER_H),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.label(semibold(title, type_scale::TITLE - 1.0, pal.text));
            if let Some(sub) = subtitle {
                ui.label(
                    RichText::new(sub)
                        .font(regular_font(type_scale::LABEL))
                        .color(pal.text_3),
                );
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                actions(ui);
            });
        },
    );
}

/// Editorial page header: display title, muted subtitle, right-aligned actions.
pub fn page_header(ui: &mut Ui, title: &str, subtitle: &str, actions: impl FnOnce(&mut Ui)) {
    let pal = p();
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(vec2(w, PAGE_HEADER_H), Sense::hover());
    let painter = ui.painter();
    painter.text(
        rect.left_top() + vec2(0.0, 14.0),
        Align2::LEFT_CENTER,
        title,
        semibold_font(type_scale::DISPLAY),
        pal.text,
    );
    painter.text(
        rect.left_top() + vec2(0.0, 40.0),
        Align2::LEFT_CENTER,
        subtitle,
        regular_font(type_scale::LABEL + 0.5),
        pal.text_3,
    );
    place(
        ui,
        Rect::from_min_max(
            pos2(rect.center().x, rect.top()),
            pos2(rect.right(), rect.top() + 30.0),
        ),
        Layout::right_to_left(Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            actions(ui);
        },
    );
}

/// Height of [`page_header`].
pub const PAGE_HEADER_H: f32 = 52.0;

/// Rounded filter chip.
pub fn chip(ui: &mut Ui, label: &str, active: bool) -> Response {
    let pal = p();
    let g = text_galley(ui, label, regular_font(type_scale::LABEL), pal.text);
    let (rect, resp) = ui.allocate_exact_size(vec2(g.size().x + 24.0, 28.0), Sense::click());
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let (fill, stroke, fg) = if active {
            (pal.accent_soft, alpha(pal.accent, 0.5), pal.accent)
        } else if resp.hovered() {
            (pal.hover, pal.line_strong, pal.text)
        } else {
            (Color32::TRANSPARENT, pal.line, pal.text_2)
        };
        ui.painter().rect(
            rect,
            CornerRadius::same(14),
            fill,
            Stroke::new(1.0, stroke),
            StrokeKind::Inside,
        );
        ui.painter().galley(rect.center() - g.size() / 2.0, g, fg);
    }
    resp
}

/// Lays out text in a given font. The galley uses a placeholder color, so the color passed
/// to `Painter::galley` at paint time decides the final text color.
pub fn text_galley(
    ui: &Ui,
    text: &str,
    font: egui::FontId,
    _measure_color: Color32,
) -> Arc<Galley> {
    ui.painter()
        .layout_no_wrap(text.to_owned(), font, Color32::PLACEHOLDER)
}

/// Paints `text` left-aligned at `pos` and elides with "…" if wider than `max_w`.
pub fn paint_text_fit(
    painter: &Painter,
    pos: Pos2,
    align: Align2,
    text: &str,
    font: egui::FontId,
    color: Color32,
    max_w: f32,
) -> Rect {
    let mut job = egui::text::LayoutJob::single_section(
        text.to_owned(),
        egui::TextFormat::simple(font, color),
    );
    job.wrap = egui::text::TextWrapping::truncate_at_width(max_w.max(8.0));
    let galley = painter.layout_job(job);
    let rect = align.anchor_size(pos, galley.size());
    painter.galley(rect.min, galley, color);
    rect
}

// ─────────────────────────────────────────────────────────────────────────────
// Buttons
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Btn {
    Primary,
    Secondary,
    Ghost,
}

/// Painted button with optional leading icon. Height defaults to [`metrics::CONTROL_H`].
pub fn button(ui: &mut Ui, kind: Btn, icon: Option<IconKind>, label: &str) -> Response {
    button_h(ui, kind, icon, label, metrics::CONTROL_H, 0.0)
}

pub fn button_sm(ui: &mut Ui, kind: Btn, icon: Option<IconKind>, label: &str) -> Response {
    button_h(ui, kind, icon, label, metrics::CONTROL_H_SM, 0.0)
}

pub fn button_h(
    ui: &mut Ui,
    kind: Btn,
    icon: Option<IconKind>,
    label: &str,
    height: f32,
    min_width: f32,
) -> Response {
    let pal = p();
    let font_size = if height < metrics::CONTROL_H {
        type_scale::LABEL - 0.5
    } else {
        type_scale::LABEL
    };
    let galley = text_galley(ui, label, semibold_font(font_size), pal.text);
    let pad_x = if label.is_empty() { 0.0 } else { 12.0 };
    let icon_w = if icon.is_some() { 14.0 } else { 0.0 };
    let icon_gap = if icon.is_some() && !label.is_empty() {
        7.0
    } else {
        0.0
    };
    let content_w = icon_w + icon_gap + galley.size().x;
    let width = (content_w + pad_x * 2.0).max(min_width).max(height);
    let (rect, resp) = ui.allocate_exact_size(vec2(width, height), Sense::click());
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let pressed = resp.is_pointer_button_down_on();
        let enabled = ui.is_enabled();
        let radius = CornerRadius::same(metrics::CONTROL_RADIUS);

        let (fill, stroke, fg) = match kind {
            Btn::Primary => {
                let f = if pressed {
                    pal.accent_fill.gamma_multiply(0.88)
                } else if hovered {
                    pal.accent_fill_hover
                } else {
                    pal.accent_fill
                };
                (f, Stroke::NONE, pal.on_accent)
            }
            Btn::Secondary => {
                let f = if pressed {
                    pal.pressed
                } else if hovered {
                    pal.hover
                } else {
                    pal.raised
                };
                let st = if hovered { pal.line_strong } else { pal.line };
                (f, Stroke::new(1.0, st), pal.text)
            }
            Btn::Ghost => {
                let f = if pressed {
                    pal.pressed
                } else if hovered {
                    pal.hover
                } else {
                    Color32::TRANSPARENT
                };
                (f, Stroke::NONE, if hovered { pal.text } else { pal.text_2 })
            }
        };
        let fg = if enabled { fg } else { alpha(fg, 0.5) };
        let painter = ui.painter();
        painter.rect(rect, radius, fill, stroke, StrokeKind::Inside);
        if kind == Btn::Primary && enabled {
            // Fine specular top edge for tactile depth.
            painter.line_segment(
                [
                    pos2(rect.left() + 5.0, rect.top() + 0.5),
                    pos2(rect.right() - 5.0, rect.top() + 0.5),
                ],
                Stroke::new(1.0, Color32::from_white_alpha(46)),
            );
        }
        if resp.has_focus() {
            focus_ring(painter, rect, metrics::CONTROL_RADIUS);
        }

        let mut x = rect.center().x - content_w / 2.0;
        if let Some(ic) = icon {
            draw_icon(
                painter,
                pos2(x + icon_w / 2.0, rect.center().y),
                13.0,
                ic,
                fg,
            );
            x += icon_w + icon_gap;
        }
        if !label.is_empty() {
            let galley = text_galley(ui, label, semibold_font(font_size), fg);
            let y = rect.center().y - galley.size().y / 2.0;
            ui.painter().galley(pos2(x, y), galley, fg);
        }
    }
    resp
}

/// Square icon-only button with tooltip.
pub fn icon_button(ui: &mut Ui, kind: IconKind, tooltip: &str, size: f32) -> Response {
    let pal = p();
    let (rect, resp) = ui.allocate_exact_size(vec2(size, size), Sense::click());
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let fill = if resp.is_pointer_button_down_on() {
            pal.pressed
        } else if resp.hovered() {
            pal.hover
        } else {
            Color32::TRANSPARENT
        };
        ui.painter()
            .rect_filled(rect, CornerRadius::same(metrics::CONTROL_RADIUS), fill);
        let col = if resp.hovered() { pal.text } else { pal.text_2 };
        draw_icon(ui.painter(), rect.center(), 14.0, kind, col);
    }
    if tooltip.is_empty() {
        resp
    } else {
        resp.on_hover_text(tooltip)
    }
}

pub fn focus_ring(painter: &Painter, rect: Rect, radius: u8) {
    let pal = p();
    painter.rect_stroke(
        rect.expand(2.0),
        CornerRadius::same(radius + 2),
        Stroke::new(1.5, alpha(pal.accent, 0.8)),
        StrokeKind::Outside,
    );
}

/// Copy-to-clipboard button with inline "Copied" confirmation.
pub fn copy_button(ui: &mut Ui, id_salt: &str, text: &str, label: &str, kind: Btn) -> Response {
    let id = Id::unique(("enif_copy", id_salt));
    let now = ui.input(|i| i.time);
    let copied_at: Option<f64> = ui.data(|d| d.get_temp(id));
    let showing = copied_at.is_some_and(|t| now - t < COPY_FEEDBACK_SECS);
    let resp = if showing {
        let r = button_sm(ui, kind, Some(IconKind::Check), "Copied");
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(250));
        r
    } else {
        button_sm(ui, kind, Some(IconKind::Copy), label)
    };
    if resp.clicked() {
        ui.ctx().copy_text(text.to_owned());
        ui.data_mut(|d| d.insert_temp(id, now));
    }
    resp
}

// ─────────────────────────────────────────────────────────────────────────────
// Toggle switch
// ─────────────────────────────────────────────────────────────────────────────

/// Fluent-style toggle switch with optional trailing label.
pub fn toggle(ui: &mut Ui, on: &mut bool, label: &str) -> Response {
    let pal = p();
    let track = vec2(36.0, 20.0);
    let label_galley = (!label.is_empty())
        .then(|| text_galley(ui, label, regular_font(type_scale::LABEL + 0.5), pal.text));
    let label_w = label_galley.as_ref().map_or(0.0, |g| g.size().x + 8.0);
    let (rect, mut resp) =
        ui.allocate_exact_size(vec2(track.x + label_w, track.y.max(20.0)), Sense::click());
    let resp_c = resp.clone().on_hover_cursor(CursorIcon::PointingHand);
    if resp_c.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let t = ui.ctx().animate_bool_with_time(resp.id, *on, ANIM_SECS);
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let tr = Rect::from_min_size(pos2(rect.left(), rect.center().y - track.y / 2.0), track);
        let hovered = resp.hovered();
        let enabled = ui.is_enabled();
        let off_stroke = if hovered { pal.text_2 } else { pal.text_3 };
        let fill = lerp_color(Color32::TRANSPARENT, pal.accent_fill, t);
        let stroke_col = lerp_color(off_stroke, pal.accent_fill, t);
        painter.rect(
            tr,
            CornerRadius::same(10),
            fill,
            Stroke::new(1.0, stroke_col),
            StrokeKind::Inside,
        );
        let knob_r = if hovered { 6.0 } else { 5.0 } + t * 0.5;
        let x = egui::lerp((tr.left() + 10.0)..=(tr.right() - 10.0), t);
        let knob_col = lerp_color(off_stroke, pal.on_accent, t);
        painter.circle_filled(pos2(x, tr.center().y), knob_r, knob_col);
        if resp.has_focus() {
            focus_ring(painter, tr, 10);
        }
        if let Some(g) = label_galley {
            let col = if !enabled {
                pal.text_3
            } else if *on {
                pal.text
            } else {
                pal.text_2
            };
            let gp = pos2(tr.right() + 8.0, rect.center().y - g.size().y / 2.0);
            painter.galley(gp, g, col);
        }
    }
    resp
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgba_premultiplied(
        l(a.r(), b.r()),
        l(a.g(), b.g()),
        l(a.b(), b.b()),
        l(a.a(), b.a()),
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// Segmented control
// ─────────────────────────────────────────────────────────────────────────────

pub fn segmented_h<T: Copy + PartialEq>(
    ui: &mut Ui,
    id_salt: &str,
    current: &mut T,
    options: &[(T, &str)],
    height: f32,
) -> bool {
    let pal = p();
    let pad = 3.0;
    let seg_pad = if height < metrics::CONTROL_H {
        9.0
    } else {
        12.0
    };
    let font = semibold_font(type_scale::LABEL - 0.5);
    let widths: Vec<f32> = options
        .iter()
        .map(|(_, l)| text_galley(ui, l, font.clone(), pal.text).size().x + seg_pad * 2.0)
        .collect();
    let total_w = widths.iter().sum::<f32>() + pad * 2.0;
    let (rect, _) = ui.allocate_exact_size(vec2(total_w, height), Sense::hover());
    let id = ui.scope_id().with(("enif_seg", id_salt));

    let mut changed = false;
    let mut x = rect.left() + pad;
    let mut seg_rects = Vec::with_capacity(options.len());
    for (i, w) in widths.iter().enumerate() {
        let r = Rect::from_min_size(
            pos2(x, rect.top() + pad),
            vec2(*w, rect.height() - pad * 2.0),
        );
        seg_rects.push(r);
        let resp = ui
            .interact(r, id.with(i), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);
        if resp.clicked() && *current != options[i].0 {
            *current = options[i].0;
            changed = true;
        }
        x += w;
    }

    if !ui.is_rect_visible(rect) {
        return changed;
    }
    let painter = ui.painter();
    painter.rect(
        rect,
        CornerRadius::same(metrics::CONTROL_RADIUS + 1),
        pal.input,
        Stroke::new(1.0, pal.line_soft),
        StrokeKind::Inside,
    );

    if let Some(active) = options.iter().position(|(v, _)| *v == *current) {
        let target = seg_rects[active];
        let ax = ui
            .ctx()
            .animate_value_with_time(id.with("x"), target.left(), ANIM_SECS);
        let aw = ui
            .ctx()
            .animate_value_with_time(id.with("w"), target.width(), ANIM_SECS);
        let thumb = Rect::from_min_size(pos2(ax, target.top()), vec2(aw, target.height()));
        painter.rect_filled(
            thumb.translate(vec2(0.0, 1.0)),
            CornerRadius::same(metrics::CONTROL_RADIUS - 1),
            alpha(Color32::BLACK, if pal.dark { 0.35 } else { 0.06 }),
        );
        painter.rect(
            thumb,
            CornerRadius::same(metrics::CONTROL_RADIUS - 1),
            if pal.dark { pal.pressed } else { pal.surface },
            Stroke::new(1.0, pal.line),
            StrokeKind::Inside,
        );
    }

    for (i, (val, label)) in options.iter().enumerate() {
        let r = seg_rects[i];
        let hovered = ui.rect_contains_pointer(r);
        let col = if *val == *current || hovered {
            pal.text
        } else {
            pal.text_2
        };
        painter.text(r.center(), Align2::CENTER_CENTER, *label, font.clone(), col);
    }
    changed
}

/// Optional trailing count/status pill: text + color.
pub type Pill = Option<(String, Color32)>;

/// Underlined tab bar (editorial page tabs) with optional count pills.
pub fn tab_bar<T: Copy + PartialEq>(
    ui: &mut Ui,
    id_salt: &str,
    current: &mut T,
    tabs: &[(T, &str, Pill)],
) {
    let pal = p();
    let id = ui.scope_id().with(("enif_tabs", id_salt));
    let font = semibold_font(type_scale::BODY);
    let height = 36.0;
    let full_w = ui.available_width();
    let (bar, _) = ui.allocate_exact_size(vec2(full_w, height), Sense::hover());
    let painter = ui.painter().clone();
    painter.line_segment(
        [
            bar.left_bottom() - vec2(0.0, 0.5),
            bar.right_bottom() - vec2(0.0, 0.5),
        ],
        Stroke::new(1.0, pal.line),
    );

    let mut x = bar.left();
    let mut active_rect = None;
    for (i, (val, label, count)) in tabs.iter().enumerate() {
        let g = text_galley(ui, label, font.clone(), pal.text);
        let pill_g = count
            .as_ref()
            .map(|(t, _)| text_galley(ui, t, semibold_font(type_scale::CAPTION - 0.5), pal.text));
        let pill_w = pill_g.as_ref().map_or(0.0, |g| g.size().x + 12.0 + 6.0);
        let w = g.size().x + pill_w;
        let r = Rect::from_min_size(pos2(x, bar.top()), vec2(w, height));
        let resp = ui
            .interact(r, id.with(i), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);
        if resp.clicked() {
            *current = *val;
        }
        let active = *current == *val;
        let col = if active || resp.hovered() {
            pal.text
        } else {
            pal.text_2
        };
        let ty = r.center().y - g.size().y / 2.0 - 2.0;
        painter.galley(pos2(r.left(), ty), g.clone(), col);
        if let (Some(pg), Some((_, pc))) = (pill_g, count) {
            let pr = Rect::from_min_size(
                pos2(r.left() + g.size().x + 6.0, r.center().y - 9.0 - 2.0),
                vec2(pg.size().x + 12.0, 18.0),
            );
            painter.rect_filled(pr, CornerRadius::same(9), alpha(*pc, 0.16));
            painter.galley(
                pos2(pr.left() + 6.0, pr.center().y - pg.size().y / 2.0),
                pg,
                *pc,
            );
        }
        if active {
            active_rect = Some(r);
        }
        x += w + 26.0;
    }
    if let Some(r) = active_rect {
        let ax = ui
            .ctx()
            .animate_value_with_time(id.with("x"), r.left(), ANIM_SECS);
        let aw = ui
            .ctx()
            .animate_value_with_time(id.with("w"), r.width(), ANIM_SECS);
        painter.rect_filled(
            Rect::from_min_size(pos2(ax, bar.bottom() - 2.0), vec2(aw, 2.0)),
            CornerRadius::same(1),
            pal.accent,
        );
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Text fields
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Default, Clone, Copy)]
pub struct FieldOpts {
    pub password: bool,
    pub mono: bool,
    pub icon: Option<IconKind>,
    pub height: Option<f32>,
}

/// Recessed single-line text field with hover border and accent focus glow.
pub fn text_field(
    ui: &mut Ui,
    text: &mut String,
    hint: &str,
    width: f32,
    opts: FieldOpts,
) -> Response {
    let pal = p();
    let height = opts.height.unwrap_or(metrics::CONTROL_H);
    let bg_idx = ui.painter().add(Shape::Noop);
    let left_pad: i8 = if opts.icon.is_some() { 32 } else { 11 };
    let font = if opts.mono {
        mono_font(type_scale::LABEL)
    } else {
        regular_font(type_scale::BODY)
    };
    let v_pad = ((height - font.size * 1.25) / 2.0).max(2.0) as i8;
    let te = TextEdit::singleline(text)
        .frame(Frame::NONE.inner_margin(Margin {
            left: left_pad,
            right: 10,
            top: v_pad,
            bottom: v_pad,
        }))
        .font(font)
        .text_color(pal.text)
        .password(opts.password)
        .align(Align2::LEFT_CENTER)
        .hint_text(RichText::new(hint).color(pal.text_3))
        .min_size(vec2(width, height))
        .desired_width(width);
    let resp = ui.add(te);
    let rect = resp.rect;
    let focused = resp.has_focus();
    let hovered = resp.hovered();
    let radius = CornerRadius::same(metrics::CONTROL_RADIUS);
    let border = if focused {
        pal.accent
    } else if hovered {
        pal.line_strong
    } else {
        pal.line
    };
    let mut shapes = vec![];
    if focused {
        shapes.push(Shape::rect_stroke(
            rect.expand(1.5),
            CornerRadius::same(metrics::CONTROL_RADIUS + 2),
            Stroke::new(3.0, alpha(pal.accent, 0.22)),
            StrokeKind::Outside,
        ));
    }
    shapes.push(Shape::rect_filled(rect, radius, pal.input));
    // Inner top shade gives the field its recessed feel.
    shapes.push(Shape::line_segment(
        [
            pos2(rect.left() + 4.0, rect.top() + 1.5),
            pos2(rect.right() - 4.0, rect.top() + 1.5),
        ],
        Stroke::new(
            1.0,
            alpha(Color32::BLACK, if pal.dark { 0.35 } else { 0.04 }),
        ),
    ));
    shapes.push(Shape::rect_stroke(
        rect,
        radius,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    ));
    ui.painter().set(bg_idx, Shape::Vec(shapes));
    if let Some(ic) = opts.icon {
        draw_icon(
            ui.painter(),
            pos2(rect.left() + 17.0, rect.center().y),
            13.0,
            ic,
            if focused { pal.accent } else { pal.text_3 },
        );
    }
    resp
}

/// Multi-line recessed text area.
pub fn text_area(ui: &mut Ui, text: &mut String, hint: &str, width: f32, rows: usize) -> Response {
    let pal = p();
    let bg_idx = ui.painter().add(Shape::Noop);
    let te = TextEdit::multiline(text)
        .frame(Frame::NONE)
        .margin(Margin::symmetric(11, 9))
        .font(regular_font(type_scale::BODY))
        .text_color(pal.text)
        .hint_text(RichText::new(hint).color(pal.text_3))
        .desired_rows(rows)
        .desired_width(width);
    let resp = ui.add(te);
    let rect = resp.rect;
    let border = if resp.has_focus() {
        pal.accent
    } else if resp.hovered() {
        pal.line_strong
    } else {
        pal.line
    };
    ui.painter().set(
        bg_idx,
        Shape::Vec(vec![
            Shape::rect_filled(rect, CornerRadius::same(metrics::CONTROL_RADIUS), pal.input),
            Shape::rect_stroke(
                rect,
                CornerRadius::same(metrics::CONTROL_RADIUS),
                Stroke::new(1.0, border),
                StrokeKind::Inside,
            ),
        ]),
    );
    resp
}

// ─────────────────────────────────────────────────────────────────────────────
// Dropdown
// ─────────────────────────────────────────────────────────────────────────────

/// Painted dropdown trigger + popup menu. `content` adds [`menu_item`]s.
pub fn dropdown<R>(
    ui: &mut Ui,
    selected: &str,
    width: f32,
    content: impl FnOnce(&mut Ui) -> R,
) -> Option<R> {
    let pal = p();
    let (rect, resp) = ui.allocate_exact_size(vec2(width, metrics::CONTROL_H), Sense::click());
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);
    let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&resp));
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let fill = if resp.hovered() || open {
            pal.hover
        } else {
            pal.raised
        };
        let border = if open {
            pal.accent
        } else if resp.hovered() {
            pal.line_strong
        } else {
            pal.line
        };
        painter.rect(
            rect,
            CornerRadius::same(metrics::CONTROL_RADIUS),
            fill,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        paint_text_fit(
            painter,
            pos2(rect.left() + 11.0, rect.center().y),
            Align2::LEFT_CENTER,
            selected,
            regular_font(type_scale::BODY),
            pal.text,
            rect.width() - 40.0,
        );
        draw_icon(
            painter,
            pos2(rect.right() - 16.0, rect.center().y),
            12.0,
            IconKind::ChevronDown,
            pal.text_2,
        );
        if resp.has_focus() {
            focus_ring(painter, rect, metrics::CONTROL_RADIUS);
        }
    }
    egui::Popup::menu(&resp)
        .width(width)
        .gap(4.0)
        .frame(
            Frame::NONE
                .fill(pal.raised)
                .stroke(Stroke::new(1.0, pal.line))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(5))
                .shadow(egui::epaint::Shadow {
                    offset: [0, 8],
                    blur: 24,
                    spread: 0,
                    color: pal.shadow,
                }),
        )
        .show(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            content(ui)
        })
        .map(|r| r.inner)
}

/// Menu row with optional trailing meta text and a check mark when selected.
pub fn menu_item(ui: &mut Ui, label: &str, meta: &str, selected: bool) -> Response {
    let pal = p();
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 30.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        if resp.hovered() {
            painter.rect_filled(rect, CornerRadius::same(5), pal.hover);
        }
        if selected {
            painter.rect_filled(
                Rect::from_min_size(
                    pos2(rect.left() + 1.0, rect.center().y - 7.0),
                    vec2(3.0, 14.0),
                ),
                CornerRadius::same(2),
                pal.accent,
            );
        }
        let meta_w = if meta.is_empty() {
            0.0
        } else {
            let g = text_galley(ui, meta, mono_font(type_scale::CAPTION), pal.text_3);
            let mw = g.size().x;
            ui.painter().galley(
                pos2(rect.right() - 10.0 - mw, rect.center().y - g.size().y / 2.0),
                g,
                pal.text_3,
            );
            mw + 14.0
        };
        paint_text_fit(
            ui.painter(),
            pos2(rect.left() + 12.0, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            regular_font(type_scale::BODY),
            if selected { pal.text } else { pal.text_2 },
            rect.width() - 24.0 - meta_w,
        );
    }
    resp
}

// ─────────────────────────────────────────────────────────────────────────────
// Stepper & slider
// ─────────────────────────────────────────────────────────────────────────────

/// Numeric stepper: [−] value [+], drag horizontally on the value or scroll to adjust.
#[allow(clippy::too_many_arguments)]
pub fn stepper(
    ui: &mut Ui,
    id_salt: &str,
    value: &mut f64,
    min: f64,
    max: f64,
    step: f64,
    decimals: usize,
    prefix: &str,
    width: f32,
) -> bool {
    let pal = p();
    let height = metrics::CONTROL_H;
    let (rect, _) = ui.allocate_exact_size(vec2(width, height), Sense::hover());
    let id = ui.scope_id().with(("enif_stepper", id_salt));
    let btn_w = 26.0;
    let minus_r = Rect::from_min_size(rect.min, vec2(btn_w, height));
    let plus_r = Rect::from_min_size(pos2(rect.right() - btn_w, rect.top()), vec2(btn_w, height));
    let mid_r = Rect::from_min_max(
        pos2(minus_r.right(), rect.top()),
        pos2(plus_r.left(), rect.bottom()),
    );

    let minus = ui
        .interact(minus_r, id.with("m"), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let plus = ui
        .interact(plus_r, id.with("p"), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let mid = ui
        .interact(mid_r, id.with("v"), Sense::drag())
        .on_hover_cursor(CursorIcon::ResizeHorizontal);

    let before = *value;
    if minus.clicked() {
        *value -= step;
    }
    if plus.clicked() {
        *value += step;
    }
    if mid.dragged() {
        let acc_id = id.with("acc");
        let mut acc: f32 = ui.data(|d| d.get_temp(acc_id)).unwrap_or(0.0);
        acc += mid.drag_delta().x;
        let px_per_step = 6.0;
        let steps = (acc / px_per_step).trunc();
        acc -= steps * px_per_step;
        *value += steps as f64 * step;
        ui.data_mut(|d| d.insert_temp(acc_id, acc));
    }
    *value = value.clamp(min, max);
    if decimals == 0 {
        *value = value.round();
    }
    let changed = (*value - before).abs() > f64::EPSILON;

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let hovered = ui.rect_contains_pointer(rect);
        painter.rect(
            rect,
            CornerRadius::same(metrics::CONTROL_RADIUS),
            pal.input,
            Stroke::new(1.0, if hovered { pal.line_strong } else { pal.line }),
            StrokeKind::Inside,
        );
        for (r, resp, ic) in [
            (minus_r, &minus, IconKind::Minus),
            (plus_r, &plus, IconKind::Plus),
        ] {
            if resp.hovered() {
                painter.rect_filled(r.shrink(3.0), CornerRadius::same(4), pal.hover);
            }
            draw_icon(
                painter,
                r.center(),
                10.0,
                ic,
                if resp.hovered() { pal.text } else { pal.text_2 },
            );
        }
        let text = format!("{prefix}{:.*}", decimals, *value);
        painter.text(
            mid_r.center(),
            Align2::CENTER_CENTER,
            text,
            mono_font(type_scale::LABEL),
            pal.text,
        );
    }
    changed
}

pub fn stepper_u32(
    ui: &mut Ui,
    id_salt: &str,
    value: &mut u32,
    range: (u32, u32),
    step: u32,
    prefix: &str,
    width: f32,
) -> bool {
    let mut v = f64::from(*value);
    let changed = stepper(
        ui,
        id_salt,
        &mut v,
        f64::from(range.0),
        f64::from(range.1),
        f64::from(step),
        0,
        prefix,
        width,
    );
    if changed {
        *value = v as u32;
    }
    changed
}

pub fn stepper_u16(
    ui: &mut Ui,
    id_salt: &str,
    value: &mut u16,
    range: (u16, u16),
    prefix: &str,
    width: f32,
) -> bool {
    let mut v = f64::from(*value);
    let changed = stepper(
        ui,
        id_salt,
        &mut v,
        f64::from(range.0),
        f64::from(range.1),
        1.0,
        0,
        prefix,
        width,
    );
    if changed {
        *value = v as u16;
    }
    changed
}

/// Painted slider with filled track and ring knob. Returns `true` when the value changed.
pub fn slider(
    ui: &mut Ui,
    id_salt: &str,
    value: &mut f64,
    min: f64,
    max: f64,
    step: f64,
    width: f32,
) -> bool {
    let pal = p();
    let height = 22.0;
    let (rect, _) = ui.allocate_exact_size(vec2(width, height), Sense::hover());
    let id = ui.scope_id().with(("enif_slider", id_salt));
    let resp = ui
        .interact(rect, id, Sense::click_and_drag())
        .on_hover_cursor(CursorIcon::PointingHand);
    let knob_r = 8.0;
    let track = Rect::from_min_max(
        pos2(rect.left() + knob_r, rect.center().y - 2.0),
        pos2(rect.right() - knob_r, rect.center().y + 2.0),
    );
    let before = *value;
    let enabled = ui.is_enabled();
    if enabled
        && (resp.dragged() || resp.clicked())
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let t = ((pos.x - track.left()) / track.width()).clamp(0.0, 1.0) as f64;
        let raw = min + t * (max - min);
        *value = ((raw / step).round() * step).clamp(min, max);
    }
    let changed = (*value - before).abs() > f64::EPSILON;

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let span = (max - min).max(f64::EPSILON);
        let t = ((*value - min) / span).clamp(0.0, 1.0) as f32;
        let kx = track.left() + track.width() * t;
        painter.rect_filled(track, CornerRadius::same(2), pal.line_strong);
        let fill_col = if enabled { pal.accent_fill } else { pal.text_4 };
        painter.rect_filled(
            Rect::from_min_max(track.min, pos2(kx, track.max.y)),
            CornerRadius::same(2),
            fill_col,
        );
        let hovered = resp.hovered() || resp.dragged();
        let kc = pos2(kx, track.center().y);
        painter.circle(
            kc,
            knob_r,
            if pal.dark { pal.pressed } else { pal.surface },
            Stroke::new(1.0, pal.line_strong),
        );
        let inner = if resp.dragged() {
            3.5
        } else if hovered {
            5.0
        } else {
            4.2
        };
        painter.circle_filled(kc, inner, fill_col);
    }
    changed
}

// ─────────────────────────────────────────────────────────────────────────────
// Tags, dots, stats
// ─────────────────────────────────────────────────────────────────────────────

/// Compact rounded tag (quantization, backend, status).
pub fn tag(ui: &mut Ui, text: &str, fg: Color32, bg: Color32) -> Response {
    let g = text_galley(ui, text, semibold_font(type_scale::CAPTION - 0.5), fg);
    let size = vec2(g.size().x + 12.0, 19.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect_filled(rect, CornerRadius::same(4), bg);
        ui.painter().galley(
            pos2(rect.left() + 6.0, rect.center().y - g.size().y / 2.0),
            g,
            fg,
        );
    }
    resp
}

/// Neutral outline tag.
pub fn tag_outline(ui: &mut Ui, text: &str) -> Response {
    let pal = p();
    let g = text_galley(ui, text, mono_font(type_scale::CAPTION - 0.5), pal.text_2);
    let size = vec2(g.size().x + 12.0, 19.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0, pal.line_strong),
            StrokeKind::Inside,
        );
        ui.painter().galley(
            pos2(rect.left() + 6.0, rect.center().y - g.size().y / 2.0),
            g,
            pal.text_2,
        );
    }
    resp
}

/// Status dot with optional soft pulse halo.
pub fn status_dot(painter: &Painter, center: Pos2, color: Color32, pulse: Option<f64>) {
    if let Some(time) = pulse {
        let phase = (time % 2.0 / 2.0) as f32;
        painter.circle_filled(
            center,
            3.5 + phase * 6.0,
            alpha(color, 0.35 * (1.0 - phase)),
        );
    }
    painter.circle_filled(center, 3.5, color);
}

// ─────────────────────────────────────────────────────────────────────────────
// Meters & charts
// ─────────────────────────────────────────────────────────────────────────────

pub fn paint_progress(ui: &Ui, rect: Rect, frac: Option<f32>, color: Color32, track: Color32) {
    let painter = ui.painter();
    let radius = CornerRadius::same((rect.height() / 2.0).round() as u8);
    painter.rect_filled(rect, radius, track);
    match frac {
        Some(f) => {
            let f = f.clamp(0.0, 1.0);
            if f > 0.0 {
                let w = (rect.width() * f).max(rect.height());
                let fill = Rect::from_min_size(rect.min, vec2(w, rect.height()));
                painter.rect_filled(fill, radius, color);
                // Moving sheen highlights live progress.
                let time = ui.input(|i| i.time);
                let phase = (time % 1.8 / 1.8) as f32;
                let sx = fill.left() + (fill.width() + 60.0) * phase - 60.0;
                let sheen = Rect::from_min_max(
                    pos2(sx.max(fill.left()), fill.top()),
                    pos2((sx + 60.0).min(fill.right()), fill.bottom()),
                );
                if sheen.width() > 0.0 {
                    painter.rect_filled(sheen, radius, Color32::from_white_alpha(28));
                }
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(50));
            }
        }
        None => {
            let time = ui.input(|i| i.time);
            let phase = (time % 1.4 / 1.4) as f32;
            let seg_w = rect.width() * 0.28;
            let x = rect.left() - seg_w + (rect.width() + seg_w) * phase;
            let seg = Rect::from_min_max(
                pos2(x.max(rect.left()), rect.top()),
                pos2((x + seg_w).min(rect.right()), rect.bottom()),
            );
            if seg.width() > 0.0 {
                painter.rect_filled(seg, radius, color);
            }
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(33));
        }
    }
}

/// Circular memory ring showing `frac` of capacity, with centered caption.
pub fn ring(
    painter: &Painter,
    center: Pos2,
    radius: f32,
    thickness: f32,
    frac: f32,
    color: Color32,
) {
    let pal = p();
    painter.circle_stroke(center, radius, Stroke::new(thickness, pal.line));
    let f = frac.clamp(0.0, 1.0);
    if f <= 0.0 {
        return;
    }
    let steps = (64.0 * f).ceil().max(2.0) as usize;
    let a0 = -PI / 2.0;
    let pts: Vec<Pos2> = (0..=steps)
        .map(|i| {
            let a = a0 + TAU * f * i as f32 / steps as f32;
            center + vec2(a.cos(), a.sin()) * radius
        })
        .collect();
    painter.add(Shape::line(pts, Stroke::new(thickness, color)));
}

/// One segment of a stacked memory bar.
pub struct MemSeg {
    pub bytes: u64,
    pub color: Color32,
}

/// Stacked, segmented memory bar. Segments are separated by a 2px gap; the remainder
/// (free headroom) is painted as a recessed track with fine hatching.
pub fn paint_mem_bar(painter: &Painter, rect: Rect, segments: &[MemSeg], total: u64) {
    let pal = p();
    let radius = CornerRadius::same(4);
    painter.rect(
        rect,
        radius,
        pal.input,
        Stroke::new(1.0, pal.line_soft),
        StrokeKind::Inside,
    );
    if total == 0 {
        return;
    }
    // Free headroom hatching.
    let hatch = Stroke::new(1.0, alpha(pal.text_4, 0.35));
    let clip = painter.with_clip_rect(rect.shrink(1.0));
    let mut hx = rect.left() - rect.height();
    while hx < rect.right() {
        clip.line_segment(
            [
                pos2(hx, rect.bottom()),
                pos2(hx + rect.height(), rect.top()),
            ],
            hatch,
        );
        hx += 6.0;
    }

    let inner = rect.shrink(2.0);
    let mut x = inner.left();
    for seg in segments {
        if seg.bytes == 0 || x >= inner.right() {
            continue;
        }
        let frac = (seg.bytes as f64 / total as f64).clamp(0.0, 1.0) as f32;
        let w = (inner.width() * frac).max(3.0).min(inner.right() - x);
        let r = Rect::from_min_size(pos2(x, inner.top()), vec2(w, inner.height()));
        painter.rect_filled(r, CornerRadius::same(3), seg.color);
        painter.line_segment(
            [
                pos2(r.left() + 2.0, r.top() + 0.5),
                pos2(r.right() - 2.0, r.top() + 0.5),
            ],
            Stroke::new(1.0, Color32::from_white_alpha(40)),
        );
        x += w + 2.0;
    }
}

/// Smooth Catmull-Rom sampled curve through `pts`.
fn smooth(pts: &[Pos2], samples: usize) -> Vec<Pos2> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len() * samples);
    for i in 0..pts.len() - 1 {
        let p0 = if i == 0 { pts[0] } else { pts[i - 1] };
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = if i + 2 < pts.len() {
            pts[i + 2]
        } else {
            pts[i + 1]
        };
        for s in 0..samples {
            let t = s as f32 / samples as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let x = 0.5
                * ((2.0 * p1.x)
                    + (-p0.x + p2.x) * t
                    + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * t2
                    + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * t3);
            let y = 0.5
                * ((2.0 * p1.y)
                    + (-p0.y + p2.y) * t
                    + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * t2
                    + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * t3);
            out.push(pos2(x, y));
        }
    }
    out.push(*pts.last().unwrap_or(&Pos2::ZERO));
    out
}

/// Data for the multi-layer throughput chart.
pub struct ChartData<'a> {
    /// Primary series (tokens/sec), oldest → newest.
    pub values: &'a [f64],
    /// Secondary bar layer (completion tokens), same length as `values`.
    pub bars: &'a [f64],
    pub color: Color32,
    pub bar_color: Color32,
    pub unit: &'a str,
    /// Labels under the first and last sample (e.g. timestamps).
    pub x_labels: (&'a str, &'a str),
}

/// Multi-layer area chart: gridlines, gradient area, smoothed line, secondary bars,
/// dashed average reference line and peak callout.
pub fn area_chart(ui: &mut Ui, size: Vec2, data: &ChartData<'_>) {
    let pal = p();
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let painter = ui.painter_at(rect.expand(2.0));
    let axis_w = 34.0;
    let x_label_h = 16.0;
    let plot = Rect::from_min_max(
        pos2(rect.left() + axis_w, rect.top() + 6.0),
        pos2(rect.right() - 62.0, rect.bottom() - x_label_h),
    );

    if data.values.len() < 2 {
        painter.line_segment(
            [plot.left_bottom(), plot.right_bottom()],
            Stroke::new(1.0, pal.line),
        );
        for i in 1..=3 {
            let y = plot.bottom() - plot.height() * i as f32 / 3.0;
            painter.extend(Shape::dashed_line(
                &[pos2(plot.left(), y), pos2(plot.right(), y)],
                Stroke::new(1.0, pal.line_soft),
                3.0,
                4.0,
            ));
        }
        painter.text(
            plot.center(),
            Align2::CENTER_CENTER,
            "Waiting for generation requests",
            regular_font(type_scale::LABEL),
            pal.text_3,
        );
        return;
    }

    // Zoomed, nicely rounded value axis so variation stays readable.
    let vmin = data.values.iter().copied().fold(f64::INFINITY, f64::min);
    let vmax = data.values.iter().copied().fold(0.0_f64, f64::max);
    let grid_lines = 4;
    let tick = nice_ceil(((vmax - vmin).max(vmax * 0.12)).max(1.0) / 2.5);
    let lo = ((vmin / tick).floor() - 1.0).max(0.0) * tick;
    let mut hi = lo + tick * f64::from(grid_lines);
    let mut tick = tick;
    while hi < vmax * 1.04 {
        tick = nice_ceil(tick * 1.5);
        hi = lo + tick * f64::from(grid_lines);
    }
    let decimals = usize::from(tick < 1.0);
    for i in 0..=grid_lines {
        let t = i as f32 / grid_lines as f32;
        let y = plot.bottom() - plot.height() * t;
        if i == 0 {
            painter.line_segment(
                [pos2(plot.left(), y), pos2(plot.right(), y)],
                Stroke::new(1.0, pal.line),
            );
        } else {
            painter.extend(Shape::dashed_line(
                &[pos2(plot.left(), y), pos2(plot.right(), y)],
                Stroke::new(1.0, pal.line_soft),
                3.0,
                4.0,
            ));
        }
        let v = lo + tick * f64::from(i);
        painter.text(
            pos2(plot.left() - 8.0, y),
            Align2::RIGHT_CENTER,
            format!("{v:.decimals$}"),
            mono_font(type_scale::CAPTION - 1.0),
            pal.text_3,
        );
    }

    let n = data.values.len();
    let inset = 12.0;
    let x0 = plot.left() + inset;
    let step = (plot.width() - inset * 2.0) / (n - 1) as f32;
    let to_y =
        |v: f64| plot.bottom() - ((v - lo) / (hi - lo)).clamp(0.0, 1.0) as f32 * plot.height();

    // X labels (first / last sample).
    painter.text(
        pos2(x0, plot.bottom() + 9.0),
        Align2::LEFT_CENTER,
        data.x_labels.0,
        mono_font(type_scale::CAPTION - 1.0),
        pal.text_3,
    );
    painter.text(
        pos2(x0 + step * (n - 1) as f32, plot.bottom() + 9.0),
        Align2::RIGHT_CENTER,
        data.x_labels.1,
        mono_font(type_scale::CAPTION - 1.0),
        pal.text_3,
    );

    // Layer 1: secondary bars (completion tokens), normalized to 40% of plot height.
    let bmax = data.bars.iter().copied().fold(0.0_f64, f64::max).max(1.0);
    for (i, &b) in data.bars.iter().enumerate().take(n) {
        let h = ((b / bmax) as f32 * plot.height() * 0.4).max(2.0);
        let x = x0 + i as f32 * step;
        let bw = (step * 0.22).clamp(6.0, 16.0);
        let r = Rect::from_min_max(
            pos2(x - bw / 2.0, plot.bottom() - h),
            pos2(x + bw / 2.0, plot.bottom()),
        );
        painter.rect_filled(
            r,
            CornerRadius {
                nw: 3,
                ne: 3,
                sw: 0,
                se: 0,
            },
            alpha(data.bar_color, 0.18),
        );
    }

    // Layer 2: gradient area under the smoothed curve.
    let raw: Vec<Pos2> = data
        .values
        .iter()
        .enumerate()
        .map(|(i, &v)| pos2(x0 + i as f32 * step, to_y(v)))
        .collect();
    let curve: Vec<Pos2> = smooth(&raw, 12)
        .into_iter()
        .map(|q| pos2(q.x, q.y.clamp(plot.top(), plot.bottom())))
        .collect();
    let mut mesh = Mesh::default();
    let top_col = alpha(data.color, if pal.dark { 0.30 } else { 0.22 });
    let bot_col = alpha(data.color, 0.0);
    for q in &curve {
        mesh.colored_vertex(*q, top_col);
        mesh.colored_vertex(pos2(q.x, plot.bottom()), bot_col);
    }
    for i in 0..curve.len().saturating_sub(1) {
        let a = (i * 2) as u32;
        mesh.add_triangle(a, a + 1, a + 2);
        mesh.add_triangle(a + 1, a + 3, a + 2);
    }
    painter.add(Shape::mesh(mesh));

    // Layer 3: average reference line.
    let avg = data.values.iter().sum::<f64>() / n as f64;
    let ay = to_y(avg);
    painter.extend(Shape::dashed_line(
        &[pos2(plot.left(), ay), pos2(plot.right(), ay)],
        Stroke::new(1.0, alpha(pal.text_2, 0.7)),
        5.0,
        4.0,
    ));
    let avg_label = format!("avg {avg:.1}");
    painter.text(
        pos2(plot.right() + 8.0, ay),
        Align2::LEFT_CENTER,
        avg_label,
        mono_font(type_scale::CAPTION - 1.0),
        pal.text_2,
    );

    // Layer 4: the line itself + points.
    painter.add(Shape::line(curve, Stroke::new(2.0, data.color)));
    for q in &raw {
        painter.circle(*q, 2.6, pal.surface, Stroke::new(1.5, data.color));
    }

    // Peak callout.
    if let Some((pi, &pv)) = data
        .values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
    {
        let pp = raw[pi];
        painter.circle_filled(pp, 4.0, data.color);
        painter.circle_stroke(pp, 7.0, Stroke::new(1.0, alpha(data.color, 0.45)));
        let label = format!("peak {pv:.1} {}", data.unit);
        let g = painter.layout_no_wrap(
            label,
            semibold_font(type_scale::CAPTION - 0.5),
            pal.on_accent,
        );
        let w = g.size().x + 12.0;
        let h = g.size().y + 4.0;
        let mut x = pp.x - w / 2.0;
        x = x.clamp(plot.left(), plot.right() - w);
        let y = (pp.y - h - 10.0).max(rect.top());
        let br = Rect::from_min_size(pos2(x, y), vec2(w, h));
        painter.rect_filled(br, CornerRadius::same(4), data.color);
        painter.galley(br.min + vec2(6.0, 2.0), g, pal.on_accent);
    }

    // Hover crosshair.
    if let Some(hp) = resp.hover_pos()
        && plot.contains(hp)
    {
        let i = ((((hp.x - x0) / step).max(0.0)).round() as usize).min(n - 1);
        let q = raw[i];
        painter.line_segment(
            [pos2(q.x, plot.top()), pos2(q.x, plot.bottom())],
            Stroke::new(1.0, pal.line_strong),
        );
        painter.circle_filled(q, 4.0, data.color);
        let txt = format!("{:.1} {}", data.values[i], data.unit);
        let g = painter.layout_no_wrap(txt, mono_font(type_scale::CAPTION), pal.text);
        let tr = Rect::from_min_size(
            pos2(
                (q.x + 8.0).min(plot.right() - g.size().x - 10.0),
                plot.top(),
            ),
            g.size() + vec2(10.0, 6.0),
        );
        painter.rect(
            tr,
            CornerRadius::same(4),
            pal.raised,
            Stroke::new(1.0, pal.line),
            StrokeKind::Inside,
        );
        painter.galley(tr.min + vec2(5.0, 3.0), g, pal.text);
    }
}

fn nice_ceil(v: f64) -> f64 {
    let mag = 10f64.powf(v.log10().floor());
    let n = v / mag;
    let nice = if n <= 1.0 {
        1.0
    } else if n <= 2.0 {
        2.0
    } else if n <= 2.5 {
        2.5
    } else if n <= 5.0 {
        5.0
    } else {
        10.0
    };
    nice * mag
}

/// Labeled big-number statistic (overline label above a tabular value + unit).
pub fn stat(ui: &mut Ui, label: &str, value: &str, unit: &str, value_color: Color32) -> Rect {
    let pal = p();
    let lg = text_galley(
        ui,
        &label.to_uppercase(),
        semibold_font(type_scale::OVERLINE),
        pal.text_3,
    );
    let vg = text_galley(ui, value, semibold_font(type_scale::STAT), value_color);
    let ug = text_galley(ui, unit, regular_font(type_scale::LABEL), pal.text_3);
    let w = lg.size().x.max(
        vg.size().x
            + if unit.is_empty() {
                0.0
            } else {
                ug.size().x + 4.0
            },
    );
    let h = lg.size().y + 2.0 + vg.size().y;
    let (rect, _) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
    let painter = ui.painter();
    painter.galley(rect.min, lg.clone(), pal.text_3);
    let vy = rect.top() + lg.size().y + 2.0;
    let vsize = vg.size();
    painter.galley(pos2(rect.left(), vy), vg, value_color);
    if !unit.is_empty() {
        let baseline = vy + vsize.y - ug.size().y - 3.0;
        painter.galley(pos2(rect.left() + vsize.x + 4.0, baseline), ug, pal.text_3);
    }
    rect
}

/// Bespoke empty-state block: muted icon, headline, hint.
pub fn empty_state(ui: &mut Ui, kind: IconKind, title: &str, hint: &str) {
    let pal = p();
    ui.vertical_centered(|ui| {
        let (r, _) = ui.allocate_exact_size(vec2(40.0, 40.0), Sense::hover());
        ui.painter()
            .rect_filled(r, CornerRadius::same(10), pal.raised);
        draw_icon(ui.painter(), r.center(), 18.0, kind, pal.text_2);
        ui.add_space(10.0);
        ui.label(semibold(title, type_scale::BODY + 0.5, pal.text));
        ui.add_space(2.0);
        ui.label(
            RichText::new(hint)
                .font(regular_font(type_scale::LABEL))
                .color(pal.text_3),
        );
    });
}
