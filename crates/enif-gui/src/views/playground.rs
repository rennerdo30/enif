use eframe::egui::{self, Align, Button, Color32, Layout, RichText, ScrollArea, Stroke, Ui, vec2};

use crate::app::{EnifApp, PlaygroundMessage};
use crate::backend::BackendCommand;
use crate::theme::{Palette, badge, card_frame, mono, semibold, subcard_frame};

pub fn draw(app: &mut EnifApp, ui: &mut Ui) {
    // Explicit secondary utility header
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(semibold("Quick Test Playground", 14.0, Palette::TEXT_PRIMARY));
            badge(ui, "SANITY CHECK", Palette::TEXT_SECONDARY, Palette::BG_ELEVATED);
            ui.label(
                RichText::new("Secondary utility — sends live OpenAI requests to your local Enif server.")
                    .color(Palette::TEXT_MUTED)
                    .size(12.0),
            );
        });

        ui.add_space(6.0);

        ui.horizontal(|ui| {
            ui.label(RichText::new("Target Slot").color(Palette::TEXT_SECONDARY).size(12.0));
            let active_model = app
                .playground_model
                .clone()
                .or_else(|| app.slots.first().map(|s| s.model_id.clone()))
                .unwrap_or_else(|| "No model loaded".to_string());

            egui::ComboBox::from_id_salt("playground_model_combo")
                .width(260.0)
                .selected_text(&active_model)
                .show_ui(ui, |ui| {
                    for s in &app.slots {
                        if ui
                            .selectable_label(
                                app.playground_model.as_deref() == Some(s.model_id.as_str()),
                                &s.model_id,
                            )
                            .clicked()
                        {
                            app.playground_model = Some(s.model_id.clone());
                        }
                    }
                    if app.config.server.jit_load {
                        for m in &app.local_models {
                            if !app.slots.iter().any(|s| s.model_id == m.id)
                                && ui
                                    .selectable_label(
                                        app.playground_model.as_deref() == Some(m.id.as_str()),
                                        format!("{} (JIT)", m.id),
                                    )
                                    .clicked()
                            {
                                app.playground_model = Some(m.id.clone());
                            }
                        }
                    }
                });

            ui.label(RichText::new("Temp").color(Palette::TEXT_SECONDARY).size(12.0));
            ui.add(
                egui::DragValue::new(&mut app.playground_temperature)
                    .range(0.0..=2.0)
                    .speed(0.05)
                    .fixed_decimals(2),
            );

            ui.label(RichText::new("Max Tokens").color(Palette::TEXT_SECONDARY).size(12.0));
            ui.add(
                egui::DragValue::new(&mut app.playground_max_tokens)
                    .range(32..=32768)
                    .speed(32),
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.small_button("Clear").clicked() {
                    app.playground_messages.clear();
                    app.playground_last_metrics = None;
                }
                if let Some((ttft, tps)) = app.playground_last_metrics {
                    let mut parts = Vec::new();
                    if let Some(ms) = ttft {
                        parts.push(format!("TTFT {ms}ms"));
                    }
                    if let Some(t) = tps {
                        parts.push(format!("{t:.1} tok/s"));
                    }
                    if !parts.is_empty() {
                        badge(ui, &parts.join(" · "), Palette::GREEN, Palette::GREEN_BG);
                    }
                }
            });
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("System").color(Palette::TEXT_SECONDARY).size(12.0));
            ui.add(
                egui::TextEdit::singleline(&mut app.playground_system_prompt)
                    .hint_text("Optional system prompt")
                    .desired_width(ui.available_width()),
            );
        });
    });

    ui.add_space(10.0);

    // Compact transcript + input box
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        let avail_h = ui.available_height().max(260.0);
        ui.set_min_height(avail_h);

        let transcript_h = (avail_h - 68.0).max(160.0);
        ScrollArea::vertical()
            .id_salt("playground_transcript_scroll")
            .min_scrolled_height(transcript_h)
            .max_height(transcript_h)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.set_min_height(transcript_h);
                if app.playground_messages.is_empty() {
                    ui.add_space(36.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("Send a quick prompt to verify your loaded model and inspect latency / tok/s.")
                                .color(Palette::TEXT_MUTED),
                        );
                    });
                } else {
                    for msg in &app.playground_messages {
                        let (label, accent, bg) = if msg.role == "user" {
                            ("USER", Palette::ACCENT, Palette::BG_ELEVATED)
                        } else {
                            ("ASSISTANT", Palette::GREEN, Palette::BG_INPUT)
                        };
                        egui::Frame::NONE
                            .fill(bg)
                            .stroke(Stroke::new(1.0, Palette::BORDER_SUBTLE))
                            .corner_radius(6)
                            .inner_margin(egui::Margin::symmetric(10, 8))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(semibold(label, 10.5, accent));
                                ui.add_space(2.0);
                                ui.label(RichText::new(&msg.content).color(Palette::TEXT_PRIMARY));
                            });
                        ui.add_space(6.0);
                    }
                }
            });

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let input_w = (ui.available_width() - 94.0).max(200.0);
            let resp = ui.add(
                egui::TextEdit::singleline(&mut app.playground_input)
                    .hint_text("Type a quick test prompt and press Enter…")
                    .desired_width(input_w),
            );

            let can_send = !app.playground_streaming
                && !app.playground_input.trim().is_empty()
                && app.server_running;
            let btn_clicked = ui
                .add_enabled(
                    can_send,
                    Button::new(semibold(
                        if app.playground_streaming {
                            "Streaming…"
                        } else {
                            "Send"
                        },
                        12.5,
                        Color32::WHITE,
                    ))
                    .fill(Color32::from_rgb(2, 132, 199))
                    .min_size(vec2(82.0, 28.0)),
                )
                .clicked();
            let enter_pressed =
                resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let submit = can_send && (enter_pressed || btn_clicked);

            if submit {
                let model = app
                    .playground_model
                    .clone()
                    .or_else(|| app.slots.first().map(|s| s.model_id.clone()))
                    .unwrap_or_else(|| "default".to_string());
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
        });

        if !app.server_running {
            ui.add_space(4.0);
            subcard_frame().show(ui, |ui| {
                ui.label(mono(
                    "Start the Local Server in the top bar before testing.",
                    11.5,
                    Palette::AMBER,
                ));
            });
        }
    });
}
