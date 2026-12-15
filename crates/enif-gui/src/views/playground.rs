//! Playground: a restrained sanity-check scratchpad against the live local endpoint.
//! Deliberately secondary to the server — no chat history management, just verify & measure.

use eframe::egui::{
    self, Align, CornerRadius, Layout, Rect, RichText, ScrollArea, Sense, Stroke, Ui, pos2, vec2,
};

use super::short_model_name;
use crate::app::{EnifApp, PlaygroundMessage};
use crate::backend::BackendCommand;
use crate::theme::{metrics, mono_font, overline, p, regular, regular_font, semibold, type_scale};
use crate::widgets::{
    Btn, FieldOpts, IconKind, PAGE_HEADER_H, button_h, button_sm, dropdown, empty_state, hairline,
    menu_item, page_header, panel_at, slider, stat, stepper_u32, tag, text_area, text_field,
};

const SIDEBAR_W: f32 = 300.0;
const COMPOSER_H: f32 = 40.0;
const MIN_H: f32 = 420.0;

pub fn draw(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    let mut clear = false;
    page_header(
        ui,
        "Playground",
        "Quick sanity check against the live endpoint — measure first-token latency and speed",
        |ui| {
            if button_sm(ui, Btn::Ghost, Some(IconKind::Trash), "Clear").clicked() {
                clear = true;
            }
            tag(ui, "UTILITY", pal.text_2, pal.raised);
        },
    );
    if clear && !app.playground_streaming {
        app.playground_image = None;
        app.playground_messages.clear();
        app.playground_last_metrics = None;
    }
    ui.add_space(8.0);

    let w = ui.available_width();
    let h = (app.canvas_size.y - PAGE_HEADER_H - 8.0 - app.banner_height()).max(MIN_H);
    let origin = ui.cursor().min;
    let side = Rect::from_min_size(pos2(origin.x + w - SIDEBAR_W, origin.y), vec2(SIDEBAR_W, h));
    let main = Rect::from_min_size(origin, vec2(w - SIDEBAR_W - metrics::GAP, h));
    panel_at(ui, main, |ui| draw_transcript(app, ui));
    panel_at(ui, side, |ui| draw_settings(app, ui));
}

fn target_model(app: &EnifApp) -> Option<String> {
    app.playground_model
        .clone()
        .or_else(|| app.slots.first().map(|s| s.model_id.clone()))
}

fn task(app: &EnifApp) -> &'static str {
    let Some(id) = target_model(app) else {
        return "chat";
    };
    let slot = app.slots.iter().find(|s| s.model_id == id);
    let preset = slot
        .map(|s| s.preset.clone())
        .unwrap_or_else(|| app.config.preset_for(&id));
    if let Some(m) = app.local_models.iter().find(|m| m.id == id) {
        return m.task(&preset);
    }
    match slot.map(|s| s.engine) {
        Some(enif_core::ModelEngine::WhisperCpp) => "audio",
        Some(enif_core::ModelEngine::StableDiffusionCpp) => "images",
        _ if preset.reranking => "rerank",
        _ if preset.embeddings => "embeddings",
        _ => "chat",
    }
}

fn draw_settings(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    let w = ui.available_width();
    ui.spacing_mut().item_spacing.y = 0.0;

    ui.label(overline("Target model"));
    ui.add_space(6.0);
    let selected = target_model(app)
        .as_deref()
        .map(short_model_name)
        .unwrap_or("No model loaded")
        .to_string();
    let mut pick = None;
    dropdown(ui, &selected, w, |ui| {
        for s in &app.slots {
            if menu_item(
                ui,
                short_model_name(&s.model_id),
                "loaded",
                app.playground_model.as_deref() == Some(s.model_id.as_str()),
            )
            .clicked()
            {
                pick = Some(s.model_id.clone());
            }
        }
        if app.config.server.jit_load {
            for m in &app.local_models {
                if !app.slots.iter().any(|s| s.model_id == m.id)
                    && menu_item(
                        ui,
                        short_model_name(&m.id),
                        "on request",
                        app.playground_model.as_deref() == Some(m.id.as_str()),
                    )
                    .clicked()
                {
                    pick = Some(m.id.clone());
                }
            }
        }
    });
    if let Some(id) = pick
        && !app.playground_streaming
    {
        app.playground_model = Some(id);
        app.playground_messages.clear();
        app.playground_input.clear();
        app.playground_last_metrics = None;
        app.playground_image = None;
    }
    ui.add_space(10.);
    let kind = task(app);
    let ready = app.server_running && !app.playground_streaming && target_model(app).is_some();
    ui.add_enabled_ui(ready,|ui|{
        if button_sm(ui,Btn::Secondary,None,"Run sample").on_hover_text("Send one inference request. This can load or swap models. Speech uses one second of silence.").clicked(){check(app,true,None);}
    });
    if kind != "chat" {
        ui.add_space(12.);
        ui.label(overline(match kind {
            "audio" => "Transcription",
            "speech" => "Text to speech",
            "images" => "Image generation",
            "rerank" => "Rerank documents",
            _ => "Text embeddings",
        }));
        match kind {
            "audio" => {
                ui.label("Choose a recording below to transcribe it.");
            }
            "speech" => {
                ui.label("Enter text below to speak it.");
                // The generated WAV arrives in the same slot as a generated image.
                if let Some(data) = &app.playground_image
                    && button_sm(ui, Btn::Secondary, None, "Save WAV").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_file_name("speech.wav")
                        .save_file()
                {
                    use std::io::Write;
                    if let Err(e) =
                        std::fs::File::create_new(path).and_then(|mut f| f.write_all(data))
                    {
                        app.push_toast(e.to_string(), true);
                    }
                }
            }
            "rerank" => {
                ui.label("One document per line. Enter your query below.");
                text_area(ui, &mut app.playground_documents, "Documents", w, 5);
            }
            "images" => {
                ui.label("Enter an image prompt below.");
                if let Some(data) = &app.playground_image
                    && button_sm(ui, Btn::Secondary, None, "Save PNG").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_file_name("image.png")
                        .save_file()
                {
                    use std::io::Write;
                    if let Err(e) =
                        std::fs::File::create_new(path).and_then(|mut f| f.write_all(data))
                    {
                        app.push_toast(e.to_string(), true);
                    }
                }
            }
            _ => {
                ui.label("Enter text to inspect the vector dimensions and first values.");
            }
        }
        return;
    }
    ui.add_space(18.0);

    ui.horizontal(|ui| {
        ui.label(overline("Temperature"));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(format!("{:.2}", app.playground_temperature))
                    .font(mono_font(type_scale::LABEL))
                    .color(pal.text),
            );
        });
    });
    ui.add_space(4.0);
    let mut t = f64::from(app.playground_temperature);
    if slider(ui, "pg_temp", &mut t, 0.0, 2.0, 0.05, w) {
        app.playground_temperature = t as f32;
    }
    ui.add_space(16.0);

    ui.horizontal(|ui| {
        ui.label(overline("Max tokens"));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            stepper_u32(
                ui,
                "pg_max",
                &mut app.playground_max_tokens,
                (32, 32768),
                32,
                "",
                120.0,
            );
        });
    });
    ui.add_space(18.0);

    ui.label(overline("System prompt"));
    ui.add_space(6.0);
    text_area(
        ui,
        &mut app.playground_system_prompt,
        "Optional system prompt",
        w,
        3,
    );
    ui.add_space(18.0);
    hairline(ui);
    ui.add_space(14.0);

    ui.label(overline("Last run"));
    ui.add_space(10.0);
    let (ttft, tps) = app.playground_last_metrics.unwrap_or((None, None));
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 36.0;
        stat(
            ui,
            "First token",
            &ttft.map_or("—".into(), |t| t.to_string()),
            if ttft.is_some() { "ms" } else { "" },
            pal.text,
        );
        stat(
            ui,
            "Speed",
            &tps.map_or("—".into(), |t| format!("{t:.1}")),
            if tps.is_some() { "tok/s" } else { "" },
            pal.text,
        );
    });
    ui.add_space(14.0);
    let note = if app.server_running {
        "Requests go through the same OpenAI-compatible endpoint your clients use."
    } else {
        "Start the server from the title bar to send requests."
    };
    ui.add(
        egui::Label::new(regular(
            note,
            type_scale::CAPTION,
            if app.server_running {
                pal.text_3
            } else {
                pal.amber
            },
        ))
        .wrap(),
    );
}

fn draw_transcript(app: &mut EnifApp, ui: &mut Ui) {
    let pal = p();
    let full = ui.max_rect();
    let list = Rect::from_min_max(
        full.min,
        pos2(full.right(), full.bottom() - COMPOSER_H - 16.0),
    );
    let composer = Rect::from_min_max(pos2(full.left(), full.bottom() - COMPOSER_H), full.max);
    let model_label = target_model(app)
        .as_deref()
        .map(short_model_name)
        .unwrap_or("assistant")
        .to_string();
    let time = ui.input(|i| i.time);

    crate::widgets::place(ui, list, Layout::top_down(Align::Min), |ui| {
        if app.playground_messages.is_empty() {
            ui.add_space((list.height() / 2.0 - 60.0).max(0.0));
            empty_state(
                ui,
                IconKind::Playground,
                "Send a quick prompt",
                "Verify a loaded model responds and see real first-token latency and tok/s.",
            );
            return;
        }
        ScrollArea::vertical()
            .id_salt("pg_transcript")
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                let n = app.playground_messages.len();
                for (i, msg) in app.playground_messages.iter().enumerate() {
                    let user = msg.role == "user";
                    let w = ui.available_width();
                    egui::Frame::NONE
                        .fill(if user {
                            pal.raised
                        } else {
                            egui::Color32::TRANSPARENT
                        })
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(egui::Margin::symmetric(14, 12))
                        .show(ui, |ui| {
                            ui.set_width(w - 28.0);
                            ui.horizontal(|ui| {
                                let (col, label) = if user {
                                    (pal.accent, "You".to_string())
                                } else {
                                    (pal.green, model_label.clone())
                                };
                                let (r, _) =
                                    ui.allocate_exact_size(vec2(8.0, 12.0), Sense::hover());
                                ui.painter().circle_filled(r.center(), 3.0, col);
                                ui.label(semibold(label, type_scale::LABEL, pal.text_2));
                            });
                            ui.add_space(6.0);
                            let streaming = !user && i + 1 == n && app.playground_streaming;
                            let mut text = msg.content.clone();
                            if streaming && ((time * 2.0) as i64) % 2 == 0 {
                                text.push('▍');
                            }
                            if text.is_empty() {
                                text = "…".into();
                            }
                            ui.add(
                                egui::Label::new(
                                    RichText::new(text)
                                        .font(regular_font(type_scale::BODY + 0.5))
                                        .color(pal.text),
                                )
                                .wrap(),
                            );
                        });
                    ui.add_space(8.0);
                }
            });
    });

    // Composer.
    ui.painter().line_segment(
        [
            pos2(full.left(), composer.top() - 8.0),
            pos2(full.right(), composer.top() - 8.0),
        ],
        Stroke::new(1.0, pal.line_soft),
    );
    crate::widgets::place(ui, composer, Layout::left_to_right(Align::Center), |ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        if task(app) == "audio" {
            ui.add_enabled_ui(app.server_running && !app.playground_streaming, |ui| {
                if button_sm(ui, Btn::Primary, None, "Transcribe audio file…").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a"])
                        .pick_file()
                {
                    check(app, false, Some(path));
                }
            });
            return;
        }
        let can_send = !app.playground_streaming
            && !app.playground_input.trim().is_empty()
            && app.server_running;
        let send_w = 108.0;
        let resp = text_field(
            ui,
            &mut app.playground_input,
            if app.server_running {
                "Type a sanity-check prompt and press Enter"
            } else {
                "Start the server to send a prompt"
            },
            ui.available_width() - send_w - 8.0,
            FieldOpts {
                height: Some(COMPOSER_H),
                ..Default::default()
            },
        );
        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        let clicked = ui
            .add_enabled_ui(can_send, |ui| {
                button_h(
                    ui,
                    Btn::Primary,
                    Some(IconKind::Send),
                    if app.playground_streaming {
                        "Streaming"
                    } else {
                        "Send"
                    },
                    COMPOSER_H,
                    send_w,
                )
            })
            .inner
            .clicked();
        if can_send && (enter || clicked) {
            if task(app) == "chat" {
                submit(app);
            } else {
                check(app, false, None);
            }
        }
    });
}

fn check(app: &mut EnifApp, sample: bool, file: Option<std::path::PathBuf>) {
    let Some(model) = target_model(app) else {
        return;
    };
    let input = if sample {
        "A red apple on a wooden table".to_owned()
    } else if file.is_some() {
        "Transcribe audio".to_owned()
    } else {
        std::mem::take(&mut app.playground_input)
    };
    app.playground_image = None;
    app.playground_streaming = true;
    app.playground_messages = vec![
        PlaygroundMessage {
            role: "user".into(),
            content: input.clone(),
        },
        PlaygroundMessage {
            role: "assistant".into(),
            content: String::new(),
        },
    ];
    app.send(BackendCommand::ModelCheck {
        endpoint: app.active_endpoint_v1(),
        key: app.config.server.api_key.clone(),
        model,
        task: task(app),
        input,
        documents: if sample {
            "Fresh fruit\nA railway station".to_owned()
        } else {
            app.playground_documents.clone()
        },
        file,
        sample,
    });
}

fn submit(app: &mut EnifApp) {
    let model = target_model(app).unwrap_or_else(|| "default".to_string());
    let prompt = app.playground_input.trim().to_string();
    app.playground_input.clear();
    app.playground_messages.push(PlaygroundMessage {
        role: "user".into(),
        content: prompt,
    });
    let history: Vec<(String, String)> = app
        .playground_messages
        .iter()
        .map(|m| (m.role.clone(), m.content.clone()))
        .collect();
    app.playground_messages.push(PlaygroundMessage {
        role: "assistant".into(),
        content: String::new(),
    });
    app.playground_streaming = true;
    app.send(BackendCommand::PlaygroundSend {
        endpoint_v1: app.active_endpoint_v1(),
        api_key: app.config.server.api_key.clone(),
        model,
        system_prompt: app.playground_system_prompt.clone(),
        messages: history,
        temperature: app.playground_temperature,
        max_tokens: app.playground_max_tokens,
    });
}
