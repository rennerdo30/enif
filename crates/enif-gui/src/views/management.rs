//! Desktop administration. Drafts stay separate from settings saved by the rest of the window.
use crate::{
    app::{EnifApp, NavTab},
    backend::BackendCommand,
    theme::{overline, p, semibold},
    widgets::{Btn, button_sm, page_header, stat, toggle},
};
use eframe::egui::{self, Ui};
use enif_core::{
    AppConfig, ClusterConfig, ProviderConfig, ProviderKind, ReasoningEffort, RouteCondition,
    RoutePreset, RouteRequestSettings, RouteRule,
};
use enif_server::{
    cluster::ClusterView,
    usage::{StatsRange, StatsReport},
};
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct Management {
    pub cluster: Option<ClusterView>,
    pub stats: Option<Box<StatsReport>>,
    pub history: Vec<(u64, String, String)>,
    range: Option<StatsRange>,
    refreshed: Option<Instant>,
    routes: Option<Draft<Vec<RoutePreset>>>,
    providers: Option<Draft<Vec<ProviderConfig>>>,
    workers: Option<Draft<ClusterConfig>>,
    test_name: String,
    test_body: String,
    prediction: String,
}

struct Draft<T> {
    base: T,
    edit: T,
}
impl<T: Clone + PartialEq> Draft<T> {
    fn sync<'a>(d: &'a mut Option<Self>, current: &T) -> &'a mut Self {
        if d.as_ref().is_some_and(|v| {
            v.edit == v.base && *current != v.base || v.edit == *current && v.base != v.edit
        }) {
            *d = None;
        }
        d.get_or_insert_with(|| Self {
            base: current.clone(),
            edit: current.clone(),
        })
    }
    fn save(&mut self, ui: &mut Ui, current: &T) -> bool {
        let conflict = self.base != *current;
        if conflict {
            ui.colored_label(
                p().amber,
                "Changed elsewhere. Reload before editing further.",
            );
        }
        ui.horizontal(|ui| {
            let save = ui
                .add_enabled_ui(!conflict && self.edit != self.base, |ui| {
                    button_sm(ui, Btn::Primary, None, "Save changes")
                })
                .inner
                .clicked();
            if button_sm(ui, Btn::Ghost, None, "Reload").clicked() {
                self.edit = current.clone();
                self.base = current.clone();
            }
            save
        })
        .inner
    }
}

fn card(ui: &mut Ui, draw: impl FnOnce(&mut Ui)) {
    egui::Frame::new()
        .fill(p().raised)
        .stroke(egui::Stroke::new(1., p().line))
        .inner_margin(16)
        .corner_radius(12)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 8.;
            draw(ui)
        });
    ui.add_space(8.);
}
fn field(ui: &mut Ui, label: &str, value: &mut String) {
    ui.horizontal(|ui| {
        ui.add_sized([120., 24.], egui::Label::new(label));
        ui.add(egui::TextEdit::singleline(value).desired_width(f32::INFINITY));
    });
}
fn strings(ui: &mut Ui, label: &str, values: &mut Vec<String>) {
    let mut text = values.join(",");
    field(ui, label, &mut text);
    if text != values.join(",") {
        *values = text.split(',').map(String::from).collect();
    }
}
fn secret(ui: &mut Ui, value: &mut Option<String>) {
    ui.horizontal(|ui| {
        ui.label("API key");
        if let Some(key) = value {
            ui.add(
                egui::TextEdit::singleline(key)
                    .password(true)
                    .desired_width(240.),
            );
            if ui.button("Clear key").clicked() {
                *value = None;
            }
        } else if ui.button("Set key").clicked() {
            *value = Some(String::new());
        }
    });
}
fn list<T>(
    ui: &mut Ui,
    items: &mut Vec<T>,
    label: &str,
    create: impl FnOnce() -> T,
    mut draw: impl FnMut(&mut Ui, &mut T),
) {
    let mut remove = None;
    for (i, item) in items.iter_mut().enumerate() {
        ui.push_id((label, i), |ui| {
            card(ui, |ui| {
                draw(ui, item);
                if button_sm(ui, Btn::Ghost, None, "Remove").clicked() {
                    remove = Some(i);
                }
            })
        });
    }
    if let Some(i) = remove {
        items.remove(i);
    }
    if button_sm(ui, Btn::Secondary, None, label).clicked() {
        items.push(create());
    }
}
pub fn draw(app: &mut EnifApp, ui: &mut Ui) {
    let (title, detail) = match app.nav {
        NavTab::Statistics => (
            "Statistics",
            "Usage, costs and scheduling decisions on this server",
        ),
        NavTab::Routing => (
            "Routing",
            "Map model names to ordered targets and test conditions without running inference",
        ),
        NavTab::Providers => (
            "Providers",
            "Connect external APIs and expose models as provider/model",
        ),
        _ => (
            "Cluster",
            "Distribute inference between this server and connected workers",
        ),
    };
    page_header(ui, title, detail, |_| {});
    ui.add_space(10.);
    ui.push_id(app.nav, |ui| draw_section(app, ui));
}

fn draw_section(app: &mut EnifApp, ui: &mut Ui) {
    if app.nav == NavTab::Statistics {
        stats(ui, app);
        return;
    }
    let cfg = &app.config;
    let m = &mut app.management;
    let mut next = None;
    match app.nav {
        NavTab::Routing => {
            let d = Draft::sync(&mut m.routes, &cfg.presets);
            if d.save(ui, &cfg.presets) {
                match enif_server::validate_routes(d.edit.clone()) {
                    Ok(routes) => {
                        d.edit = routes.clone();
                        next = Some(AppConfig {
                            presets: routes,
                            ..cfg.clone()
                        });
                    }
                    Err(e) => {
                        app.push_toast(e, true);
                        return;
                    }
                }
            }
            ui.add_space(8.);
            card(ui, |ui| {
                ui.label(overline("Simulate draft"));
                field(ui, "Model or alias", &mut m.test_name);
                ui.add(
                    egui::TextEdit::multiline(&mut m.test_body)
                        .desired_rows(2)
                        .desired_width(f32::INFINITY)
                        .hint_text(r#"{"reasoning_effort":"high","tools":[{}]}"#),
                );
                if button_sm(ui, Btn::Secondary, None, "Test route").clicked() {
                    m.prediction = (|| -> Result<String, String> {
                        let mut body = if m.test_body.trim().is_empty() {
                            serde_json::json!({})
                        } else {
                            serde_json::from_str(&m.test_body).map_err(|e| e.to_string())?
                        };
                        if !body.is_object() || m.test_name.trim().is_empty() {
                            return Err("Enter a model name and a JSON object".into());
                        }
                        body["model"] = serde_json::json!(m.test_name.trim());
                        let draft = AppConfig {
                            presets: enif_server::validate_routes(d.edit.clone())?,
                            ..Default::default()
                        };
                        Ok(enif_server::preview_route(&draft, body).to_string())
                    })()
                    .unwrap_or_else(|e| e);
                }
                if !m.prediction.is_empty() {
                    ui.label(&m.prediction);
                }
            });
            list(
                ui,
                &mut d.edit,
                "Add routing preset",
                Default::default,
                route,
            );
        }
        NavTab::Providers => {
            let d = Draft::sync(&mut m.providers, &cfg.providers);
            if d.save(ui, &cfg.providers) {
                for item in &mut d.edit {
                    item.name = item.name.trim().into();
                    item.base_url = item.base_url.trim().into();
                }
                if !valid_entries(d.edit.iter().map(|x| (&x.name, x.endpoint())))
                    || d.edit
                        .iter()
                        .any(|x| x.models.iter().any(|m| m.id.trim().is_empty()))
                {
                    app.push_toast(
                        "Use unique names, valid HTTP(S) URLs and non-empty model IDs",
                        true,
                    );
                    return;
                }
                next = Some(AppConfig {
                    providers: d.edit.clone(),
                    ..cfg.clone()
                });
            }
            ui.add_space(8.);
            if d.edit.is_empty() {
                card(ui, |ui| {
                    ui.label(overline("No external providers"));
                    ui.label("Add an API address and the model IDs you want to make available. Local inference works without a provider.");
                });
            }
            list(ui, &mut d.edit, "Add provider", Default::default, provider);
        }
        _ => {
            let d = Draft::sync(&mut m.workers, &cfg.cluster);
            if d.save(ui, &cfg.cluster) {
                for item in &mut d.edit.nodes {
                    item.name = item.name.trim().into();
                    item.url = item.url.trim().into();
                }
                if !valid_entries(d.edit.nodes.iter().map(|x| (&x.name, x.url.clone()))) {
                    app.push_toast("Use unique worker names and valid HTTP(S) URLs", true);
                    return;
                }
                next = Some(AppConfig {
                    cluster: d.edit.clone(),
                    ..cfg.clone()
                });
            }
            ui.add_space(8.);
            card(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    toggle(ui, &mut d.edit.enabled, "Enable cluster routing");
                    toggle(ui, &mut d.edit.serve_locally, "Serve locally");
                });
            });
            if d.edit.nodes.is_empty() {
                ui.label("Add a worker to share requests with another server.");
            }
            list(
                ui,
                &mut d.edit.nodes,
                "Add worker",
                Default::default,
                |ui, node| {
                    if let Some(view) = m.cluster.as_ref().and_then(|c| {
                        c.nodes
                            .iter()
                            .find(|v| v.name == node.name && v.url == node.url)
                    }) {
                        ui.label(semibold(
                            format!(
                                "{:?}  ·  {} models  ·  {} active  ·  {}",
                                view.health,
                                view.models.len(),
                                view.forwarding,
                                view.latency_ms.map_or("–".into(), |n| format!("{n} ms"))
                            ),
                            14.,
                            p().text,
                        ));
                        if let Some(e) = &view.error {
                            ui.colored_label(p().red, e);
                        }
                    }
                    toggle(ui, &mut node.enabled, "Enabled");
                    field(ui, "Worker name", &mut node.name);
                    field(ui, "Server URL", &mut node.url);
                    secret(ui, &mut node.api_key);
                },
            );
        }
    }
    if let Some(cfg) = next {
        app.send(BackendCommand::UpdateConfig(cfg));
    }
}

fn valid_entries<'a>(rows: impl Iterator<Item = (&'a String, String)>) -> bool {
    let mut names = std::collections::HashSet::new();
    for (name, url) in rows {
        if !enif_server::valid_name(name)
            || !names.insert(name.to_ascii_lowercase())
            || !enif_server::valid_base_url(&url)
        {
            return false;
        }
    }
    true
}
fn provider(ui: &mut Ui, item: &mut ProviderConfig) {
    toggle(ui, &mut item.enabled, "Enabled");
    field(ui, "Provider name", &mut item.name);
    ui.horizontal_wrapped(|ui| {
        for kind in [
            ProviderKind::OpenAi,
            ProviderKind::Anthropic,
            ProviderKind::Gemini,
        ] {
            ui.selectable_value(&mut item.kind, kind, format!("{kind:?}"));
        }
    });
    field(ui, "API base URL", &mut item.base_url);
    if item.base_url.is_empty() {
        ui.label(item.endpoint());
    }
    secret(ui, &mut item.api_key);
    list(
        ui,
        &mut item.models,
        "Add model",
        Default::default,
        |ui, m| {
            field(ui, "Model ID", &mut m.id);
            ui.horizontal_wrapped(|ui| {
                for (v, label) in [
                    (&mut m.input_price_per_mtok, "Input $/M"),
                    (&mut m.output_price_per_mtok, "Output $/M"),
                    (&mut m.cached_price_per_mtok, "Cached $/M"),
                ] {
                    let mut enabled = v.is_some();
                    if ui.checkbox(&mut enabled, label).changed() {
                        *v = enabled.then_some(0.);
                    }
                    if let Some(n) = v {
                        ui.add(egui::DragValue::new(n).range(0.0..=1e9).speed(0.01));
                    }
                }
            });
        },
    );
}
fn effort(ui: &mut Ui, v: &mut Option<ReasoningEffort>, default: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(v, None, default);
        for level in [
            ReasoningEffort::None,
            ReasoningEffort::Minimal,
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
        ] {
            ui.selectable_value(v, Some(level), level.as_str());
        }
    });
}
fn settings(ui: &mut Ui, s: &mut RouteRequestSettings) {
    ui.label(overline("Reasoning effort"));
    effort(ui, &mut s.reasoning_effort, "Inherit");
    ui.horizontal_wrapped(|ui| {
        for (label, v, max) in [
            ("Temperature", &mut s.temperature, 2.),
            ("Top P", &mut s.top_p, 1.),
        ] {
            let mut on = v.is_some();
            if ui.checkbox(&mut on, label).changed() {
                *v = on.then_some(1.);
            }
            if let Some(n) = v {
                ui.add(egui::DragValue::new(n).range(0.0..=max).speed(0.01));
            }
        }
        let mut limit = s.max_tokens.is_some();
        if ui.checkbox(&mut limit, "Max tokens").changed() {
            s.max_tokens = limit.then_some(1024);
        }
        if let Some(n) = &mut s.max_tokens {
            ui.add(egui::DragValue::new(n).range(1..=u32::MAX));
        }
        ui.checkbox(&mut s.override_client, "Override client");
    });
}
fn condition(ui: &mut Ui, c: &mut RouteCondition) {
    use RouteCondition::*;
    ui.horizontal_wrapped(|ui| {
        for (label, value) in [
            ("Tools", Tools),
            ("Images", Images),
            ("Long context", LongContext { min_tokens: 8192 }),
            ("Reasoning", Reasoning { effort: None }),
        ] {
            if ui
                .selectable_label(
                    std::mem::discriminant(c) == std::mem::discriminant(&value),
                    label,
                )
                .clicked()
            {
                *c = value;
            }
        }
    });
    match c {
        Reasoning { effort: v } => effort(ui, v, "Any enabled"),
        LongContext { min_tokens } => {
            ui.add(
                egui::DragValue::new(min_tokens)
                    .range(1..=u64::MAX)
                    .suffix(" tokens or more"),
            );
        }
        _ => {}
    }
}
fn route(ui: &mut Ui, r: &mut RoutePreset) {
    toggle(ui, &mut r.enabled, "Enabled");
    field(ui, "Preset name", &mut r.name);
    field(ui, "Description", &mut r.description);
    strings(ui, "Aliases", &mut r.aliases);
    strings(ui, "Targets", &mut r.targets);
    ui.label("Separate names with commas. The first available target wins.");
    settings(ui, &mut r.settings);
    ui.separator();
    ui.label(overline("Rules · first match wins"));
    let mut swap = None;
    let count = r.rules.len();
    let mut index = 0;
    list(
        ui,
        &mut r.rules,
        "Add rule",
        || RouteRule {
            when: RouteCondition::Tools,
            and: vec![],
            targets: vec![],
            settings: Default::default(),
        },
        |ui, rule| {
            ui.horizontal(|ui| {
                ui.strong(format!("Rule {}", index + 1));
                if index > 0 && ui.button("Move up").clicked() {
                    swap = Some(index - 1);
                }
                if index + 1 < count && ui.button("Move down").clicked() {
                    swap = Some(index);
                }
            });
            index += 1;
            condition(ui, &mut rule.when);
            list(
                ui,
                &mut rule.and,
                "Add AND condition",
                || RouteCondition::Images,
                condition,
            );
            strings(ui, "Rule targets", &mut rule.targets);
            settings(ui, &mut rule.settings);
        },
    );
    if let Some(i) = swap
        && i + 1 < r.rules.len()
    {
        r.rules.swap(i, i + 1);
    }
}

fn stats(ui: &mut Ui, app: &mut EnifApp) {
    use StatsRange::*;
    let m = &mut app.management;
    let range = m.range.get_or_insert(Day);
    ui.horizontal_wrapped(|ui| {
        for (v, label) in [
            (Day, "24 hours"),
            (Week, "7 days"),
            (Month, "30 days"),
            (Quarter, "90 days"),
        ] {
            if ui.selectable_value(range, v, label).changed() {
                m.refreshed = None;
            }
        }
        if ui.button("Refresh").clicked() {
            m.refreshed = None;
        }
    });
    if m.refreshed
        .is_none_or(|t| t.elapsed() > Duration::from_secs(15))
    {
        m.refreshed = Some(Instant::now());
        if let Some(bridge) = &app.bridge {
            bridge.send(BackendCommand::Statistics(*range));
        }
    }
    ui.add_space(10.);
    let Some(report) = m.stats.as_ref().filter(|r| r.range == *range) else {
        ui.label("Loading statistics…");
        return;
    };
    let t = &report.totals;
    card(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 32.;
            for (label, v) in [
                ("Requests", t.requests.to_string()),
                ("Failed", t.errors.to_string()),
                (
                    "Tokens",
                    (t.prompt_tokens + t.completion_tokens).to_string(),
                ),
                ("Cost", format!("${:.4}", t.cost_usd)),
                (
                    "P95",
                    t.latency_p95_ms.map_or("–".into(), |v| format!("{v} ms")),
                ),
                ("Fallbacks", t.fallbacks.to_string()),
            ] {
                stat(ui, label, &v, "", p().text);
            }
        });
        if t.images > 0 || t.audio_seconds > 0. {
            ui.label(format!(
                "{} images · {:.1} s reported audio · {} real-time factor",
                t.images,
                t.audio_seconds,
                t.audio_rtf.map_or("–".into(), |v| format!("{v:.3}"))
            ));
        }
        if t.requests == 0 {
            ui.label("No requests in this period.");
        }
    });
    for (title, rows) in [
        ("Models", &report.by_model),
        ("Clients", &report.by_client),
        ("Routes", &report.by_route),
        ("Presets", &report.by_preset),
        ("Endpoints", &report.by_endpoint),
    ] {
        if rows.is_empty() {
            continue;
        }
        card(ui, |ui| {
            ui.label(overline(title));
            for row in rows.iter().take(10) {
                let a = &row.totals;
                ui.horizontal_wrapped(|ui| {
                    ui.strong(&row.key);
                    ui.label(format!(
                        "{} requests  ·  {} failed  ·  {} tokens  ·  ${:.4}",
                        a.requests,
                        a.errors,
                        a.prompt_tokens + a.completion_tokens,
                        a.cost_usd
                    ));
                });
            }
        });
    }
    card(ui, |ui| {
        ui.label(overline("Scheduling history"));
        if m.history.is_empty() {
            ui.label("No scheduling events since startup.");
        }
        for (time, id, detail) in &m.history {
            let when = chrono::DateTime::from_timestamp(*time as i64, 0)
                .map_or(String::new(), |d| d.format("%H:%M:%S UTC").to_string());
            ui.label(format!("{when}  ·  {id}  ·  {detail}"));
        }
    });
}
