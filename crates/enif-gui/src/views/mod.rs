pub mod hardware;
pub mod management;
pub mod models;
pub mod playground;
pub mod server;

use eframe::egui::Color32;
use enif_core::VramFitLevel;

use crate::app::EnifApp;
use crate::theme::p;

/// Model id without its `org/` prefix.
pub fn short_model_name(id: &str) -> &str {
    id.rsplit_once('/').map_or(id, |(_, name)| name)
}

/// Owner/organization part of a model id, if any.
pub fn model_org(id: &str) -> Option<&str> {
    id.split_once('/').map(|(org, _)| org)
}

/// Slot palette index of a loaded model, used to link rows with the VRAM map.
pub fn slot_index(app: &EnifApp, model_id: &str) -> Option<usize> {
    app.slots.iter().position(|s| s.model_id == model_id)
}

pub fn fit_color(fit: VramFitLevel) -> Color32 {
    let pal = p();
    match fit {
        VramFitLevel::FullGpu => pal.green,
        VramFitLevel::PartialOffload => pal.amber,
        VramFitLevel::NvmeStreaming => pal.violet,
        VramFitLevel::TooLarge => pal.red,
        VramFitLevel::Unknown => pal.text_3,
    }
}

pub fn fit_soft(fit: VramFitLevel) -> Color32 {
    let pal = p();
    match fit {
        VramFitLevel::FullGpu => pal.green_soft,
        VramFitLevel::PartialOffload => pal.amber_soft,
        VramFitLevel::NvmeStreaming => pal.violet_soft,
        VramFitLevel::TooLarge => pal.red_soft,
        VramFitLevel::Unknown => pal.raised,
    }
}

pub fn format_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

pub fn format_eta(secs: u64) -> String {
    if secs >= 3600 {
        format!("{}h {}m", secs / 3600, (secs % 3600) / 60)
    } else if secs >= 60 {
        format!("{}m {}s", secs / 60, secs % 60)
    } else {
        format!("{secs}s")
    }
}

pub fn format_ms(ms: u64) -> String {
    if ms >= 10_000 {
        format!("{:.1} s", ms as f64 / 1000.0)
    } else {
        format!("{ms} ms")
    }
}
