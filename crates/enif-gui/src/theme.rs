use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Rect,
    RichText, Stroke, TextStyle, Ui, Visuals, epaint::Shadow, vec2,
};

pub const SEMIBOLD: &str = "enif-semibold";

/// Crisp dark-mode server-first palette (slate-obsidian surfaces, high-contrast ink).
pub struct Palette;

impl Palette {
    pub const BG_CANVAS: Color32 = Color32::from_rgb(13, 16, 22);
    pub const BG_SIDEBAR: Color32 = Color32::from_rgb(17, 21, 29);
    pub const BG_SURFACE: Color32 = Color32::from_rgb(22, 27, 37);
    pub const BG_ELEVATED: Color32 = Color32::from_rgb(28, 35, 47);
    pub const BG_INPUT: Color32 = Color32::from_rgb(15, 19, 26);

    pub const BORDER: Color32 = Color32::from_rgb(41, 50, 66);
    pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(31, 38, 51);

    pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(233, 239, 247);
    pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(148, 163, 184);
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(100, 116, 139);

    pub const ACCENT: Color32 = Color32::from_rgb(56, 189, 248); // Sky 400
    pub const ACCENT_DIM: Color32 = Color32::from_rgb(20, 52, 74);

    pub const GREEN: Color32 = Color32::from_rgb(34, 197, 94);
    pub const GREEN_BG: Color32 = Color32::from_rgb(18, 49, 32);

    pub const AMBER: Color32 = Color32::from_rgb(245, 158, 11);
    pub const AMBER_BG: Color32 = Color32::from_rgb(56, 40, 16);

    pub const RED: Color32 = Color32::from_rgb(239, 68, 68);
    pub const RED_BG: Color32 = Color32::from_rgb(58, 22, 25);

    pub const PURPLE: Color32 = Color32::from_rgb(167, 139, 250);
    pub const PURPLE_BG: Color32 = Color32::from_rgb(39, 30, 64);
}

pub fn install_theme(ctx: &egui::Context) {
    install_os_fonts(ctx);

    let mut visuals = Visuals::dark();
    visuals.dark_mode = true;
    visuals.panel_fill = Palette::BG_CANVAS;
    visuals.window_fill = Palette::BG_SURFACE;
    visuals.extreme_bg_color = Palette::BG_INPUT;
    visuals.faint_bg_color = Palette::BG_ELEVATED;
    visuals.code_bg_color = Palette::BG_INPUT;
    visuals.window_stroke = Stroke::new(1.0, Palette::BORDER);
    visuals.window_corner_radius = CornerRadius::same(8);
    visuals.window_shadow = Shadow::NONE;

    visuals.widgets.noninteractive.bg_fill = Palette::BG_SURFACE;
    visuals.widgets.noninteractive.weak_bg_fill = Palette::BG_SURFACE;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Palette::BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, Palette::TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(6);

    visuals.widgets.inactive.bg_fill = Palette::BG_ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = Palette::BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, Palette::BORDER);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, Palette::TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(6);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(37, 46, 62);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(37, 46, 62);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Palette::ACCENT);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, Palette::TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);

    visuals.widgets.active.bg_fill = Palette::ACCENT_DIM;
    visuals.widgets.active.weak_bg_fill = Palette::ACCENT_DIM;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, Palette::ACCENT);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, Palette::TEXT_PRIMARY);
    visuals.widgets.active.corner_radius = CornerRadius::same(6);

    visuals.selection.bg_fill = Palette::ACCENT_DIM;
    visuals.selection.stroke = Stroke::new(1.0, Palette::ACCENT);
    visuals.hyperlink_color = Palette::ACCENT;
    visuals.override_text_color = None;

    ctx.global_style_mut(|style| {
        style.visuals = visuals;
        style.spacing.item_spacing = vec2(8.0, 6.0);
        style.spacing.button_padding = vec2(10.0, 5.0);
        style.spacing.window_margin = Margin::same(12);
        style.spacing.interact_size = vec2(40.0, 26.0);
        style.text_styles.insert(
            TextStyle::Heading,
            FontId::new(16.0, FontFamily::Name(SEMIBOLD.into())),
        );
        style
            .text_styles
            .insert(TextStyle::Body, FontId::new(13.0, FontFamily::Proportional));
        style
            .text_styles
            .insert(TextStyle::Button, FontId::new(12.5, FontFamily::Proportional));
        style
            .text_styles
            .insert(TextStyle::Small, FontId::new(11.5, FontFamily::Proportional));
        style
            .text_styles
            .insert(TextStyle::Monospace, FontId::new(12.0, FontFamily::Monospace));
    });
}

fn install_os_fonts(ctx: &egui::Context) {
    let (regular, semibold, mono) = os_font_candidates();
    let mut defs = FontDefinitions::empty();

    if let Some(data) = load_first(&regular) {
        defs.font_data.insert("regular".into(), data);
        defs.families
            .entry(FontFamily::Proportional)
            .or_default()
            .push("regular".into());
    }

    if let Some(data) = load_first(&semibold) {
        defs.font_data.insert("semibold".into(), data);
        defs.families
            .entry(FontFamily::Name(SEMIBOLD.into()))
            .or_default()
            .push("semibold".into());
    } else if defs.font_data.contains_key("regular") {
        defs.families
            .entry(FontFamily::Name(SEMIBOLD.into()))
            .or_default()
            .push("regular".into());
    }

    if let Some(data) = load_first(&mono) {
        defs.font_data.insert("mono".into(), data);
        defs.families
            .entry(FontFamily::Monospace)
            .or_default()
            .push("mono".into());
    } else if defs.font_data.contains_key("regular") {
        defs.families
            .entry(FontFamily::Monospace)
            .or_default()
            .push("regular".into());
    }

    // Ensure proportional falls back to mono if needed and vice-versa.
    if defs.font_data.contains_key("regular") {
        defs.families
            .entry(FontFamily::Name(SEMIBOLD.into()))
            .or_default()
            .push("regular".into());
        defs.families
            .entry(FontFamily::Monospace)
            .or_default()
            .push("regular".into());
    }

    if !defs.font_data.is_empty() {
        ctx.set_fonts(defs);
    }
}

fn load_first(paths: &[PathBuf]) -> Option<Arc<FontData>> {
    for p in paths {
        if let Ok(bytes) = std::fs::read(p) {
            return Some(Arc::new(FontData::from_owned(bytes)));
        }
    }
    None
}

fn os_font_candidates() -> (Vec<PathBuf>, Vec<PathBuf>, Vec<PathBuf>) {
    if cfg!(windows) {
        let fonts = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
            .join("Fonts");
        (
            vec![fonts.join("segoeui.ttf"), fonts.join("arial.ttf")],
            vec![fonts.join("seguisb.ttf"), fonts.join("segoeuib.ttf")],
            vec![
                fonts.join("CascadiaMono.ttf"),
                fonts.join("consola.ttf"),
                fonts.join("lucon.ttf"),
            ],
        )
    } else if cfg!(target_os = "macos") {
        let sys = PathBuf::from("/System/Library/Fonts");
        (
            vec![sys.join("SFNS.ttf"), sys.join("Helvetica.ttc")],
            vec![sys.join("SFNS.ttf")],
            vec![
                sys.join("SFNSMono.ttf"),
                sys.join("Menlo.ttc"),
                sys.join("Monaco.ttf"),
            ],
        )
    } else {
        let mut reg = Vec::new();
        let mut sb = Vec::new();
        let mut mono = Vec::new();
        for dir in ["/usr/share/fonts", "/usr/local/share/fonts"] {
            let d = PathBuf::from(dir);
            reg.extend([
                d.join("truetype/noto/NotoSans-Regular.ttf"),
                d.join("truetype/dejavu/DejaVuSans.ttf"),
                d.join("TTF/DejaVuSans.ttf"),
                d.join("truetype/liberation/LiberationSans-Regular.ttf"),
            ]);
            sb.extend([
                d.join("truetype/noto/NotoSans-SemiBold.ttf"),
                d.join("truetype/dejavu/DejaVuSans-Bold.ttf"),
                d.join("TTF/DejaVuSans-Bold.ttf"),
            ]);
            mono.extend([
                d.join("truetype/dejavu/DejaVuSansMono.ttf"),
                d.join("TTF/DejaVuSansMono.ttf"),
                d.join("truetype/liberation/LiberationMono-Regular.ttf"),
            ]);
        }
        (reg, sb, mono)
    }
}

pub fn semibold(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text)
        .font(FontId::new(size, FontFamily::Name(SEMIBOLD.into())))
        .color(color)
}

pub fn mono(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text)
        .font(FontId::new(size, FontFamily::Monospace))
        .color(color)
}

pub fn card_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(Palette::BG_SURFACE)
        .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(12))
}

pub fn subcard_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(Palette::BG_ELEVATED)
        .stroke(Stroke::new(1.0, Palette::BORDER))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(10, 8))
}

pub fn badge(ui: &mut Ui, text: &str, fg: Color32, bg: Color32) {
    egui::Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, fg.linear_multiply(0.35)))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .font(FontId::new(11.0, FontFamily::Name(SEMIBOLD.into())))
                    .color(fg),
            );
        });
}

pub fn fit_badge(ui: &mut Ui, fit: enif_core::VramFitLevel) {
    let (fg, bg) = match fit {
        enif_core::VramFitLevel::FullGpu => (Palette::GREEN, Palette::GREEN_BG),
        enif_core::VramFitLevel::PartialOffload => (Palette::AMBER, Palette::AMBER_BG),
        enif_core::VramFitLevel::TooLarge => (Palette::RED, Palette::RED_BG),
        enif_core::VramFitLevel::Unknown => (Palette::TEXT_SECONDARY, Palette::BG_ELEVATED),
    };
    badge(ui, fit.label(), fg, bg);
}

pub fn mini_gauge(
    ui: &mut Ui,
    label: &str,
    value_text: &str,
    ratio: f32,
    fill_color: Color32,
    width: f32,
) {
    ui.allocate_ui_with_layout(
        vec2(width, 32.0),
        egui::Layout::top_down(egui::Align::Min),
        |ui| {
            ui.set_width(width);
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.horizontal(|ui| {
                ui.set_width(width);
                ui.label(semibold(label, 11.0, Palette::TEXT_SECONDARY));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(mono(value_text, 11.0, Palette::TEXT_PRIMARY));
                });
            });
            let (rect, _) = ui.allocate_exact_size(vec2(width, 5.0), egui::Sense::hover());
            let p = ui.painter();
            p.rect_filled(rect, CornerRadius::same(3), Palette::BG_INPUT);
            let fill_w = (rect.width() * ratio.clamp(0.0, 1.0))
                .max(if ratio > 0.0 { 2.0 } else { 0.0 });
            let fill_rect = Rect::from_min_size(rect.min, vec2(fill_w, rect.height()));
            p.rect_filled(fill_rect, CornerRadius::same(3), fill_color);
        },
    );
}
