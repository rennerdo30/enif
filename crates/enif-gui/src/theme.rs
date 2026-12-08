use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Rect,
    RichText, Stroke, TextStyle, Ui, Visuals, epaint::Shadow, vec2,
};

pub const SEMIBOLD: &str = "enif-semibold";
pub const ICONS: &str = "enif-icons";

pub fn has_icon_font(ctx: &egui::Context) -> bool {
    ctx.fonts(|f| f.definitions().font_data.contains_key("icons"))
}

/// Refined dark workstation palette with clear 3-tier surface hierarchy and high contrast.
pub struct Palette;

impl Palette {
    // Canvas & chrome tiers
    pub const BG_CANVAS: Color32 = Color32::from_rgb(9, 12, 17);
    pub const BG_CHROME: Color32 = Color32::from_rgb(13, 17, 25);
    pub const BG_SURFACE: Color32 = Color32::from_rgb(17, 22, 33);
    pub const BG_ELEVATED: Color32 = Color32::from_rgb(22, 29, 43);
    pub const BG_HOVER: Color32 = Color32::from_rgb(30, 39, 57);
    pub const BG_INPUT: Color32 = Color32::from_rgb(10, 14, 21);

    // Borders & subtle specular hairlines
    pub const BORDER: Color32 = Color32::from_rgb(36, 47, 67);
    pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(27, 35, 51);
    pub const BORDER_HIGHLIGHT: Color32 = Color32::from_rgb(52, 67, 94);

    // Typography hierarchy
    pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(238, 243, 250);
    pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(148, 163, 184);
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(100, 116, 139);

    // Semantic accents
    pub const ACCENT: Color32 = Color32::from_rgb(56, 189, 248); // Sky 400
    pub const ACCENT_SOLID: Color32 = Color32::from_rgb(14, 165, 233); // Sky 500
    pub const ACCENT_DIM: Color32 = Color32::from_rgb(17, 45, 67);

    pub const BRAND_GOLD: Color32 = Color32::from_rgb(251, 191, 36); // Enif star gold

    pub const GREEN: Color32 = Color32::from_rgb(16, 185, 129); // Emerald 500
    pub const GREEN_BRIGHT: Color32 = Color32::from_rgb(52, 211, 153);
    pub const GREEN_BG: Color32 = Color32::from_rgb(13, 44, 34);

    pub const AMBER: Color32 = Color32::from_rgb(245, 158, 11);
    pub const AMBER_BG: Color32 = Color32::from_rgb(47, 34, 14);

    pub const RED: Color32 = Color32::from_rgb(244, 63, 94); // Rose 500
    pub const RED_BG: Color32 = Color32::from_rgb(52, 18, 28);

    pub const PURPLE: Color32 = Color32::from_rgb(167, 139, 250);
    pub const PURPLE_BG: Color32 = Color32::from_rgb(35, 27, 60);

    // Slot color palette for multi-model VRAM segmentation
    pub const SLOT_COLORS: [Color32; 4] = [
        Color32::from_rgb(16, 185, 129),  // Emerald
        Color32::from_rgb(167, 139, 250), // Violet
        Color32::from_rgb(56, 189, 248),  // Sky
        Color32::from_rgb(245, 158, 11),  // Amber
    ];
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
    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.window_shadow = Shadow::NONE;

    visuals.widgets.noninteractive.bg_fill = Palette::BG_SURFACE;
    visuals.widgets.noninteractive.weak_bg_fill = Palette::BG_SURFACE;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Palette::BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, Palette::TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(7);

    visuals.widgets.inactive.bg_fill = Palette::BG_ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = Palette::BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, Palette::BORDER);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, Palette::TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(7);

    visuals.widgets.hovered.bg_fill = Palette::BG_HOVER;
    visuals.widgets.hovered.weak_bg_fill = Palette::BG_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Palette::BORDER_HIGHLIGHT);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, Palette::TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(7);

    visuals.widgets.active.bg_fill = Palette::ACCENT_DIM;
    visuals.widgets.active.weak_bg_fill = Palette::ACCENT_DIM;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, Palette::ACCENT);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, Palette::TEXT_PRIMARY);
    visuals.widgets.active.corner_radius = CornerRadius::same(7);

    visuals.selection.bg_fill = Palette::ACCENT_DIM;
    visuals.selection.stroke = Stroke::new(1.0, Palette::ACCENT);
    visuals.hyperlink_color = Palette::ACCENT;
    visuals.override_text_color = None;

    ctx.global_style_mut(|style| {
        style.visuals = visuals;
        style.spacing.item_spacing = vec2(8.0, 6.0);
        style.spacing.button_padding = vec2(11.0, 5.5);
        style.spacing.window_margin = Margin::same(14);
        style.spacing.interact_size = vec2(40.0, 28.0);
        style.spacing.combo_height = 240.0;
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
    let (regular, semibold, mono, icons) = os_font_candidates();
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

    if let Some(data) = load_first(&icons) {
        defs.font_data.insert("icons".into(), data);
        defs.families
            .entry(FontFamily::Name(ICONS.into()))
            .or_default()
            .push("icons".into());
    }

    if defs.font_data.contains_key("regular") {
        defs.families
            .entry(FontFamily::Name(SEMIBOLD.into()))
            .or_default()
            .push("regular".into());
        defs.families
            .entry(FontFamily::Monospace)
            .or_default()
            .push("regular".into());
        defs.families
            .entry(FontFamily::Name(ICONS.into()))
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

#[allow(clippy::type_complexity)]
fn os_font_candidates() -> (Vec<PathBuf>, Vec<PathBuf>, Vec<PathBuf>, Vec<PathBuf>) {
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
            vec![fonts.join("SegoeIcons.ttf"), fonts.join("segmdl2.ttf")],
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
            Vec::new(),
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
        (reg, sb, mono, Vec::new())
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

pub fn subcard_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(Palette::BG_ELEVATED)
        .stroke(Stroke::new(1.0, Palette::BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 9))
}

pub fn badge(ui: &mut Ui, text: &str, fg: Color32, bg: Color32) {
    egui::Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, fg.linear_multiply(0.32)))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .font(FontId::new(10.5, FontFamily::Name(SEMIBOLD.into())))
                    .color(fg),
            );
        });
}

pub fn fit_badge(ui: &mut Ui, fit: enif_core::VramFitLevel) {
    let (fg, bg) = match fit {
        enif_core::VramFitLevel::FullGpu => (Palette::GREEN_BRIGHT, Palette::GREEN_BG),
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
        vec2(width, 28.0),
        egui::Layout::top_down(egui::Align::Min),
        |ui| {
            ui.set_width(width);
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.horizontal(|ui| {
                ui.set_width(width);
                ui.label(semibold(label, 10.5, Palette::TEXT_MUTED));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(mono(value_text, 10.5, Palette::TEXT_PRIMARY));
                });
            });
            let (rect, _) = ui.allocate_exact_size(vec2(width, 4.5), egui::Sense::hover());
            let p = ui.painter();
            p.rect_filled(rect, CornerRadius::same(3), Palette::BG_INPUT);
            let fill_w = (rect.width() * ratio.clamp(0.0, 1.0))
                .max(if ratio > 0.0 { 2.0 } else { 0.0 });
            let fill_rect = Rect::from_min_size(rect.min, vec2(fill_w, rect.height()));
            p.rect_filled(fill_rect, CornerRadius::same(3), fill_color);
        },
    );
}
