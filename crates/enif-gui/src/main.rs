#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod backend;
mod clipboard;
mod code;
mod frame;
#[cfg(all(test, feature = "screenshots"))]
mod screenshots;
mod theme;
mod update;
mod views;
mod widgets;

use eframe::egui::{self, vec2};

static ICON_PNG: &[u8] = include_bytes!("../assets/icon-256.png");

fn load_window_icon() -> Option<egui::IconData> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(ICON_PNG));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    Some(egui::IconData {
        rgba: buf,
        width: info.width,
        height: info.height,
    })
}

fn main() -> eframe::Result<()> {
    // Started by the embedded server's scheduler as an ONNX model server: serve, then exit with its code.
    if let Some(code) = enif_onnx::run_child_if_requested() {
        std::process::exit(if code == std::process::ExitCode::SUCCESS {
            0
        } else {
            1
        });
    }
    if std::env::args()
        .skip(1)
        .any(|a| a == "--version" || a == "-V")
    {
        println!("enif-gui {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "enif=info,warn".into()),
        )
        .with_target(false)
        .init();

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Enif — Local Model Server")
        .with_inner_size(vec2(1380.0, 860.0))
        .with_min_inner_size(vec2(980.0, 640.0));
    if let Some(icon) = load_window_icon() {
        viewport = viewport.with_icon(icon);
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "Enif",
        options,
        Box::new(|cc| Ok(Box::new(app::EnifApp::new_live(cc)))),
    )
}
