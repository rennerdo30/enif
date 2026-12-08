//! Enif design system: runtime dark/light palettes, type scale, metrics and OS font loading.
//!
//! The palette is deliberately restrained: neutral graphite (or paper) surfaces, one brand
//! accent, and semantic green/amber/red reserved for state so that status reads instantly.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, RichText,
    Stroke, TextStyle, Visuals, epaint::Shadow, style::ScrollStyle, vec2,
};

pub const SEMIBOLD: &str = "enif-semibold";
pub const ICONS: &str = "enif-icons";

/// Layout metrics shared by every screen (logical points).
pub mod metrics {
    /// Outer padding of the workspace canvas.
    pub const CANVAS_PAD: f32 = 20.0;
    /// Gap between sibling panels.
    pub const GAP: f32 = 14.0;
    /// Inner padding of a panel.
    pub const PANEL_PAD: f32 = 18.0;
    /// Height of a panel header row (title + actions).
    pub const HEADER_H: f32 = 30.0;
    /// Panel corner radius.
    pub const PANEL_RADIUS: u8 = 10;
    /// Control corner radius (buttons, inputs, segmented controls).
    pub const CONTROL_RADIUS: u8 = 6;
    /// Standard control height.
    pub const CONTROL_H: f32 = 30.0;
    /// Compact control height.
    pub const CONTROL_H_SM: f32 = 26.0;
    /// Table row height.
    pub const ROW_H: f32 = 34.0;
}

/// Type scale (logical points).
pub mod type_scale {
    pub const DISPLAY: f32 = 24.0;
    pub const TITLE: f32 = 15.0;
    pub const BODY: f32 = 13.0;
    pub const LABEL: f32 = 12.0;
    pub const CAPTION: f32 = 11.0;
    pub const OVERLINE: f32 = 10.5;
    pub const STAT: f32 = 22.0;
}

/// Runtime color palette. Use [`p`] to access the active one.
pub struct Pal {
    pub dark: bool,

    // Surfaces (back → front)
    pub chrome: Color32,
    pub canvas: Color32,
    pub surface: Color32,
    pub raised: Color32,
    pub hover: Color32,
    pub pressed: Color32,
    pub input: Color32,

    // Hairlines
    pub line: Color32,
    pub line_soft: Color32,
    pub line_strong: Color32,

    // Text
    pub text: Color32,
    pub text_2: Color32,
    pub text_3: Color32,
    pub text_4: Color32,

    // Brand accent
    pub accent: Color32,
    pub accent_fill: Color32,
    pub accent_fill_hover: Color32,
    pub on_accent: Color32,
    pub accent_soft: Color32,

    // Semantic
    pub green: Color32,
    pub green_soft: Color32,
    pub amber: Color32,
    pub amber_soft: Color32,
    pub red: Color32,
    pub red_soft: Color32,
    pub violet: Color32,
    pub violet_soft: Color32,
    pub gold: Color32,

    // Caption buttons
    pub caption_hover: Color32,
    pub caption_pressed: Color32,

    // Code syntax colors
    pub syn_keyword: Color32,
    pub syn_string: Color32,
    pub syn_number: Color32,
    pub syn_flag: Color32,
    pub syn_func: Color32,
    pub syn_punct: Color32,
    pub syn_comment: Color32,

    /// Categorical colors for model slots (VRAM map, slot markers).
    pub slots: [Color32; 4],

    /// Soft drop shadow for floating surfaces.
    pub shadow: Color32,
}

pub const DARK: Pal = Pal {
    dark: true,
    chrome: Color32::from_rgb(11, 12, 15),
    canvas: Color32::from_rgb(16, 17, 21),
    surface: Color32::from_rgb(22, 24, 29),
    raised: Color32::from_rgb(28, 31, 37),
    hover: Color32::from_rgb(34, 37, 44),
    pressed: Color32::from_rgb(40, 44, 52),
    input: Color32::from_rgb(13, 14, 17),
    line: Color32::from_rgb(37, 40, 47),
    line_soft: Color32::from_rgb(30, 33, 39),
    line_strong: Color32::from_rgb(54, 58, 67),
    text: Color32::from_rgb(237, 239, 243),
    text_2: Color32::from_rgb(163, 168, 178),
    text_3: Color32::from_rgb(112, 118, 129),
    text_4: Color32::from_rgb(74, 79, 89),
    accent: Color32::from_rgb(110, 184, 255),
    accent_fill: Color32::from_rgb(96, 176, 255),
    accent_fill_hover: Color32::from_rgb(128, 194, 255),
    on_accent: Color32::from_rgb(6, 18, 33),
    accent_soft: Color32::from_rgb(24, 39, 58),
    green: Color32::from_rgb(70, 214, 145),
    green_soft: Color32::from_rgb(19, 41, 32),
    amber: Color32::from_rgb(240, 182, 80),
    amber_soft: Color32::from_rgb(45, 35, 19),
    red: Color32::from_rgb(247, 105, 112),
    red_soft: Color32::from_rgb(48, 23, 26),
    violet: Color32::from_rgb(172, 158, 255),
    violet_soft: Color32::from_rgb(34, 31, 54),
    gold: Color32::from_rgb(246, 196, 92),
    caption_hover: Color32::from_rgba_premultiplied(15, 15, 15, 15),
    caption_pressed: Color32::from_rgba_premultiplied(10, 10, 10, 10),
    syn_keyword: Color32::from_rgb(198, 146, 255),
    syn_string: Color32::from_rgb(140, 214, 160),
    syn_number: Color32::from_rgb(240, 182, 110),
    syn_flag: Color32::from_rgb(110, 184, 255),
    syn_func: Color32::from_rgb(120, 200, 230),
    syn_punct: Color32::from_rgb(128, 134, 146),
    syn_comment: Color32::from_rgb(96, 102, 114),
    slots: [
        Color32::from_rgb(96, 176, 255),
        Color32::from_rgb(172, 158, 255),
        Color32::from_rgb(78, 205, 190),
        Color32::from_rgb(236, 164, 84),
    ],
    shadow: Color32::from_rgba_premultiplied(0, 0, 0, 120),
};

pub const LIGHT: Pal = Pal {
    dark: false,
    chrome: Color32::from_rgb(238, 240, 243),
    canvas: Color32::from_rgb(245, 246, 248),
    surface: Color32::from_rgb(255, 255, 255),
    raised: Color32::from_rgb(244, 245, 248),
    hover: Color32::from_rgb(236, 238, 242),
    pressed: Color32::from_rgb(226, 229, 234),
    input: Color32::from_rgb(247, 248, 250),
    line: Color32::from_rgb(222, 225, 231),
    line_soft: Color32::from_rgb(234, 236, 240),
    line_strong: Color32::from_rgb(200, 205, 213),
    text: Color32::from_rgb(20, 22, 27),
    text_2: Color32::from_rgb(82, 88, 99),
    text_3: Color32::from_rgb(126, 132, 143),
    text_4: Color32::from_rgb(176, 181, 190),
    accent: Color32::from_rgb(10, 104, 204),
    accent_fill: Color32::from_rgb(13, 108, 206),
    accent_fill_hover: Color32::from_rgb(28, 120, 216),
    on_accent: Color32::from_rgb(255, 255, 255),
    accent_soft: Color32::from_rgb(228, 239, 252),
    green: Color32::from_rgb(18, 138, 84),
    green_soft: Color32::from_rgb(225, 244, 234),
    amber: Color32::from_rgb(176, 112, 10),
    amber_soft: Color32::from_rgb(251, 241, 220),
    red: Color32::from_rgb(200, 45, 52),
    red_soft: Color32::from_rgb(252, 230, 231),
    violet: Color32::from_rgb(104, 78, 214),
    violet_soft: Color32::from_rgb(238, 234, 252),
    gold: Color32::from_rgb(214, 150, 20),
    caption_hover: Color32::from_rgba_premultiplied(0, 0, 0, 12),
    caption_pressed: Color32::from_rgba_premultiplied(0, 0, 0, 20),
    syn_keyword: Color32::from_rgb(140, 60, 200),
    syn_string: Color32::from_rgb(30, 128, 70),
    syn_number: Color32::from_rgb(176, 100, 10),
    syn_flag: Color32::from_rgb(10, 104, 204),
    syn_func: Color32::from_rgb(0, 118, 150),
    syn_punct: Color32::from_rgb(118, 124, 136),
    syn_comment: Color32::from_rgb(150, 156, 166),
    slots: [
        Color32::from_rgb(13, 108, 206),
        Color32::from_rgb(120, 92, 226),
        Color32::from_rgb(10, 150, 136),
        Color32::from_rgb(214, 128, 20),
    ],
    shadow: Color32::from_rgba_premultiplied(0, 0, 0, 28),
};

static LIGHT_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Active palette.
pub fn p() -> &'static Pal {
    if LIGHT_ACTIVE.load(Ordering::Relaxed) {
        &LIGHT
    } else {
        &DARK
    }
}

/// Color of the slot at `index` in the categorical slot palette.
pub fn slot_color(index: usize) -> Color32 {
    let pal = p();
    pal.slots[index % pal.slots.len()]
}

/// Translucent version of a color (premultiplied-safe).
pub fn alpha(color: Color32, a: f32) -> Color32 {
    color.gamma_multiply(a.clamp(0.0, 1.0))
}

pub fn has_icon_font(ctx: &egui::Context) -> bool {
    ctx.fonts(|f| f.definitions().font_data.contains_key("icons"))
}

/// Installs fonts once and applies the requested palette.
pub fn install_theme(ctx: &egui::Context) {
    install_os_fonts(ctx);
    apply_palette(ctx, true);
}

/// Switches the active palette and egui visuals.
pub fn apply_palette(ctx: &egui::Context, dark: bool) {
    LIGHT_ACTIVE.store(!dark, Ordering::Relaxed);
    let pal = p();

    let mut visuals = if dark {
        Visuals::dark()
    } else {
        Visuals::light()
    };
    visuals.dark_mode = dark;
    visuals.panel_fill = pal.canvas;
    visuals.window_fill = pal.surface;
    visuals.extreme_bg_color = pal.input;
    visuals.text_edit_bg_color = Some(pal.input);
    visuals.faint_bg_color = pal.raised;
    visuals.code_bg_color = pal.input;
    visuals.window_stroke = Stroke::new(1.0, pal.line);
    visuals.window_corner_radius = CornerRadius::same(metrics::PANEL_RADIUS);
    visuals.menu_corner_radius = CornerRadius::same(8);
    let shadow = Shadow {
        offset: [0, 10],
        blur: 28,
        spread: 0,
        color: pal.shadow,
    };
    visuals.window_shadow = shadow;
    visuals.popup_shadow = shadow;
    visuals.warn_fg_color = pal.amber;
    visuals.error_fg_color = pal.red;

    let r = CornerRadius::same(metrics::CONTROL_RADIUS);
    let w = &mut visuals.widgets;
    w.noninteractive.bg_fill = pal.surface;
    w.noninteractive.weak_bg_fill = pal.surface;
    w.noninteractive.bg_stroke = Stroke::new(1.0, pal.line_soft);
    w.noninteractive.fg_stroke = Stroke::new(1.0, pal.text_2);
    w.noninteractive.corner_radius = r;

    w.inactive.bg_fill = pal.raised;
    w.inactive.weak_bg_fill = pal.raised;
    w.inactive.bg_stroke = Stroke::new(1.0, pal.line);
    w.inactive.fg_stroke = Stroke::new(1.0, pal.text);
    w.inactive.corner_radius = r;

    w.hovered.bg_fill = pal.hover;
    w.hovered.weak_bg_fill = pal.hover;
    w.hovered.bg_stroke = Stroke::new(1.0, pal.line_strong);
    w.hovered.fg_stroke = Stroke::new(1.0, pal.text);
    w.hovered.corner_radius = r;
    w.hovered.expansion = 0.0;

    w.active.bg_fill = pal.pressed;
    w.active.weak_bg_fill = pal.pressed;
    w.active.bg_stroke = Stroke::new(1.0, pal.accent);
    w.active.fg_stroke = Stroke::new(1.0, pal.text);
    w.active.corner_radius = r;
    w.active.expansion = 0.0;

    w.open = w.active;

    visuals.selection.bg_fill = alpha(pal.accent, 0.32);
    visuals.selection.stroke = Stroke::new(1.0, pal.accent);
    visuals.hyperlink_color = pal.accent;
    visuals.override_text_color = None;

    ctx.global_style_mut(|style| {
        style.visuals = visuals;
        style.spacing.item_spacing = vec2(8.0, 6.0);
        style.spacing.button_padding = vec2(12.0, 6.0);
        style.spacing.window_margin = Margin::same(12);
        style.spacing.menu_margin = Margin::same(6);
        style.spacing.interact_size = vec2(36.0, metrics::CONTROL_H);
        style.spacing.combo_height = 280.0;
        style.spacing.scroll = ScrollStyle {
            bar_width: 8.0,
            ..ScrollStyle::floating()
        };
        style.text_styles.insert(
            TextStyle::Heading,
            FontId::new(type_scale::TITLE, FontFamily::Name(SEMIBOLD.into())),
        );
        style.text_styles.insert(
            TextStyle::Body,
            FontId::new(type_scale::BODY, FontFamily::Proportional),
        );
        style.text_styles.insert(
            TextStyle::Button,
            FontId::new(type_scale::LABEL, FontFamily::Proportional),
        );
        style.text_styles.insert(
            TextStyle::Small,
            FontId::new(type_scale::CAPTION, FontFamily::Proportional),
        );
        style.text_styles.insert(
            TextStyle::Monospace,
            FontId::new(type_scale::LABEL, FontFamily::Monospace),
        );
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
    }

    if let Some(data) = load_first(&mono) {
        defs.font_data.insert("mono".into(), data);
        defs.families
            .entry(FontFamily::Monospace)
            .or_default()
            .push("mono".into());
    }

    if let Some(data) = load_first(&icons) {
        defs.font_data.insert("icons".into(), data);
        defs.families
            .entry(FontFamily::Name(ICONS.into()))
            .or_default()
            .push("icons".into());
    }

    // Fallback chains so every family always resolves to a loaded face.
    if defs.font_data.contains_key("regular") {
        for family in [
            FontFamily::Name(SEMIBOLD.into()),
            FontFamily::Monospace,
            FontFamily::Name(ICONS.into()),
        ] {
            defs.families
                .entry(family)
                .or_default()
                .push("regular".into());
        }
    }

    if defs.font_data.is_empty() {
        // No OS fonts found (minimal Linux container): keep egui's bundled defaults and alias
        // our custom families onto them.
        let mut fallback = FontDefinitions::default();
        let prop = fallback
            .families
            .get(&FontFamily::Proportional)
            .cloned()
            .unwrap_or_default();
        fallback
            .families
            .insert(FontFamily::Name(SEMIBOLD.into()), prop.clone());
        fallback
            .families
            .insert(FontFamily::Name(ICONS.into()), prop);
        ctx.set_fonts(fallback);
    } else {
        ctx.set_fonts(defs);
    }
}

fn load_first(paths: &[PathBuf]) -> Option<Arc<FontData>> {
    paths
        .iter()
        .find_map(|p| std::fs::read(p).ok())
        .map(|bytes| Arc::new(FontData::from_owned(bytes)))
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

pub fn semibold_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(SEMIBOLD.into()))
}

pub fn regular_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

pub fn mono_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

pub fn icon_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(ICONS.into()))
}

pub fn semibold(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text).font(semibold_font(size)).color(color)
}

pub fn regular(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text).font(regular_font(size)).color(color)
}

pub fn mono(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text).font(mono_font(size)).color(color)
}

/// Small uppercase tracking label used for section overlines and column headers.
pub fn overline(text: impl Into<String>) -> RichText {
    RichText::new(text.into().to_uppercase())
        .font(semibold_font(type_scale::OVERLINE))
        .color(p().text_3)
        .extra_letter_spacing(0.6)
}
