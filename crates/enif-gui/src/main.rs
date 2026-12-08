#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod backend;
mod code;
mod frame;
#[cfg(all(test, feature = "screenshots"))]
mod screenshots;
mod theme;
mod views;
mod widgets;

use eframe::egui::vec2;

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "enif=info,warn".into()),
        )
        .with_target(false)
        .init();

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Enif — Local Model Server")
            .with_inner_size(vec2(1380.0, 860.0))
            .with_min_inner_size(vec2(980.0, 640.0)),
        ..Default::default()
    };

    eframe::run_native(
        "Enif",
        options,
        Box::new(|cc| Ok(Box::new(app::EnifApp::new_live(cc)))),
    )
}
