use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use enif_core::{AppConfig, BackendPreference, LoadPreset, LocalModel, ModelEngine};
use enif_hf::{DownloadTaskInfo, HfGgufOption, HfRepoSummary};
use enif_hw::HardwareSnapshot;
use enif_runtime::{LoadedSlotInfo, RuntimeBinary, SchedulerSnapshot};
use enif_server::auth::AuthService;
use enif_server::{ControlEvent, Controller, ControllerOptions, RequestLogEntry};
use futures_util::StreamExt;
use tokio::sync::mpsc;

const UPDATE_CHECK_DELAY: Duration = Duration::from_secs(3);

#[derive(Debug, Clone)]
pub enum BackendEvent {
    ServerStarted {
        endpoint: String,
    },
    /// The saved configuration changed (also from the web UI or the API).
    ConfigUpdated(Box<AppConfig>),
    ServerStopped,
    ServerError(String),
    HardwareUpdated(Box<HardwareSnapshot>),
    RuntimeDiscovered(Option<RuntimeBinary>),
    RuntimesDiscovered(HashMap<ModelEngine, RuntimeBinary>),
    RuntimeInstallProgress {
        engine: ModelEngine,
        downloaded: u64,
        total: u64,
        message: String,
    },
    RuntimeInstalled {
        engine: ModelEngine,
        result: Result<RuntimeBinary, String>,
    },
    LocalModelsUpdated(Vec<LocalModel>),
    SlotsUpdated(Vec<LoadedSlotInfo>),
    ModelLoadFinished {
        model_id: String,
        result: Result<(), String>,
    },
    RequestLogsUpdated(Vec<RequestLogEntry>),
    SchedulerUpdated(SchedulerSnapshot),
    HfSearchResults(Result<Vec<HfRepoSummary>, String>),
    HfRepoFiles {
        repo_id: String,
        result: Result<Vec<HfGgufOption>, String>,
    },
    DownloadsUpdated(Vec<DownloadTaskInfo>),
    PlaygroundDelta(String),
    PlaygroundFinished {
        ttft_ms: Option<u64>,
        tokens_per_sec: Option<f64>,
        error: Option<String>,
    },
    Toast {
        message: String,
        is_error: bool,
    },
    AppUpdateChecked {
        force: bool,
        result: Result<crate::update::UpdateCheckOutcome, String>,
    },
    AppUpdateInstallFinished(Result<(), String>),
}

#[derive(Debug)]
pub enum BackendCommand {
    StartServer(AppConfig),
    StopServer,
    UpdateConfig(AppConfig),
    RescanModels(AppConfig),
    ImportModel {
        source: PathBuf,
        copy: bool,
    },
    LoadModel {
        model_id: String,
        preset: Box<LoadPreset>,
    },
    UnloadModel(String),
    UnloadAll,
    ClearRequestLogs,
    SearchHf(String),
    FetchHfFiles(String),
    StartDownload(Box<HfGgufOption>),
    PauseDownload(uuid::Uuid),
    ResumeDownload(uuid::Uuid),
    CancelDownload(uuid::Uuid),
    ClearFinishedDownloads,
    InstallRuntime {
        engine: ModelEngine,
        backend: BackendPreference,
    },
    CheckAppUpdate {
        force: bool,
    },
    InstallAppUpdate(enif_update::Candidate),
    PlaygroundSend {
        endpoint_v1: String,
        api_key: Option<String>,
        model: String,
        system_prompt: String,
        messages: Vec<(String, String)>,
        temperature: f32,
        max_tokens: u32,
    },
}

pub struct BackendBridge {
    cmd_tx: mpsc::UnboundedSender<BackendCommand>,
    event_rx: Arc<Mutex<mpsc::UnboundedReceiver<BackendEvent>>>,
}

/// Translates shared `ControlEvent`s into the desktop UI's `BackendEvent`s.
struct EventMapper {
    event_tx: mpsc::UnboundedSender<BackendEvent>,
    install_finished_engine: Option<ModelEngine>,
}

impl EventMapper {
    fn forward(&mut self, event: ControlEvent) {
        let mapped = match event {
            ControlEvent::Gateway(status) => {
                match (status.running, status.endpoint, status.error) {
                    (true, Some(endpoint), _) => BackendEvent::ServerStarted { endpoint },
                    (_, _, Some(err)) => BackendEvent::ServerError(err),
                    _ => BackendEvent::ServerStopped,
                }
            }
            ControlEvent::Hardware(hw) => BackendEvent::HardwareUpdated(hw),
            ControlEvent::Runtime(bin) => BackendEvent::RuntimeDiscovered(bin),
            ControlEvent::Runtimes(runtimes) => {
                if let Some(engine) = self.install_finished_engine.take()
                    && let Some(bin) = runtimes.get(&engine).cloned()
                {
                    let _ = self.event_tx.send(BackendEvent::RuntimeInstalled {
                        engine,
                        result: Ok(bin),
                    });
                }
                BackendEvent::RuntimesDiscovered(runtimes)
            }
            ControlEvent::RuntimeInstall(status) => {
                if status.active {
                    BackendEvent::RuntimeInstallProgress {
                        engine: status.engine,
                        downloaded: status.downloaded,
                        total: status.total,
                        message: status.message,
                    }
                } else if let Some(err) = status.error {
                    self.install_finished_engine = None;
                    BackendEvent::RuntimeInstalled {
                        engine: status.engine,
                        result: Err(err),
                    }
                } else {
                    self.install_finished_engine = Some(status.engine);
                    return;
                }
            }
            ControlEvent::Models(models) => BackendEvent::LocalModelsUpdated(models),
            ControlEvent::Slots(slots) => BackendEvent::SlotsUpdated(slots),
            ControlEvent::ModelLoadFinished { model_id, error } => {
                BackendEvent::ModelLoadFinished {
                    model_id,
                    result: error.map_or(Ok(()), Err),
                }
            }
            ControlEvent::Logs(logs) => BackendEvent::RequestLogsUpdated(logs),
            ControlEvent::Downloads(list) => BackendEvent::DownloadsUpdated(list),
            ControlEvent::Toast { message, is_error } => BackendEvent::Toast { message, is_error },
            // Runtime-install failures already surface through RuntimeInstalled(Err).
            ControlEvent::Scheduler(snapshot) => BackendEvent::SchedulerUpdated(snapshot),
            ControlEvent::ConfigChanged | ControlEvent::Cluster(_) => return,
        };
        let _ = self.event_tx.send(mapped);
    }
}

impl BackendBridge {
    pub fn spawn(initial_config: AppConfig) -> Self {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<BackendCommand>();
        let (event_tx, event_rx) = mpsc::unbounded_channel::<BackendEvent>();

        std::thread::Builder::new()
            .name("enif-backend".into())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .build()
                    .expect("create tokio runtime");

                rt.block_on(async move {
                    let auth = Arc::new(AuthService::open_default());
                    let controller =
                        Controller::new(initial_config.clone(), auth, ControllerOptions::default());
                    let mut control_rx = controller.subscribe();
                    controller.spawn_background_tasks();

                    let snapshot = controller.snapshot().await;
                    let _ =
                        event_tx.send(BackendEvent::HardwareUpdated(Box::new(snapshot.hardware)));
                    let _ = event_tx.send(BackendEvent::LocalModelsUpdated(snapshot.models));
                    let _ = event_tx.send(BackendEvent::RuntimeDiscovered(snapshot.runtime));
                    let _ = event_tx.send(BackendEvent::RuntimesDiscovered(snapshot.runtimes));

                    {
                        let mut mapper = EventMapper {
                            event_tx: event_tx.clone(),
                            install_finished_engine: None,
                        };
                        let config_source = controller.clone();
                        let config_tx = event_tx.clone();
                        tokio::spawn(async move {
                            loop {
                                match control_rx.recv().await {
                                    Ok(ControlEvent::ConfigChanged) => {
                                        let cfg = config_source.config().await;
                                        let _ = config_tx
                                            .send(BackendEvent::ConfigUpdated(Box::new(cfg)));
                                    }
                                    Ok(event) => mapper.forward(event),
                                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                                }
                            }
                        });
                    }

                    if initial_config.server.auto_start_server {
                        let _ = controller.start_gateway(None).await;
                    }

                    // Trigger one non-forced daily update check shortly after launch.
                    {
                        let event_tx = event_tx.clone();
                        tokio::spawn(async move {
                            tokio::time::sleep(UPDATE_CHECK_DELAY).await;
                            let result = crate::update::check_for_updates(false).await;
                            let _ = event_tx.send(BackendEvent::AppUpdateChecked {
                                force: false,
                                result,
                            });
                        });
                    }

                    while let Some(cmd) = cmd_rx.recv().await {
                        handle_command(&controller, &event_tx, cmd).await;
                    }

                    controller.shutdown().await;
                });
            })
            .expect("spawn backend thread");

        Self {
            cmd_tx,
            event_rx: Arc::new(Mutex::new(event_rx)),
        }
    }

    pub fn send(&self, cmd: BackendCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn drain_events(&self) -> Vec<BackendEvent> {
        let mut out = Vec::new();
        if let Ok(mut rx) = self.event_rx.lock() {
            while let Ok(ev) = rx.try_recv() {
                out.push(ev);
            }
        }
        out
    }
}

async fn handle_command(
    controller: &Controller,
    event_tx: &mpsc::UnboundedSender<BackendEvent>,
    cmd: BackendCommand,
) {
    match cmd {
        BackendCommand::StartServer(cfg) => {
            let _ = controller.start_gateway(Some(cfg)).await;
        }
        BackendCommand::StopServer => controller.stop_gateway().await,
        BackendCommand::UpdateConfig(cfg) => {
            if let Err(err) = controller.update_config(cfg).await {
                controller.toast(format!("Saving settings failed: {err}"), true);
            }
        }
        BackendCommand::RescanModels(cfg) => {
            if cfg != controller.config().await {
                let _ = controller.update_config(cfg).await;
            }
            controller.rescan_models().await;
        }
        BackendCommand::ImportModel { source, copy } => {
            match controller.import_model(source, copy).await {
                Ok(imported) => {
                    controller.toast(format!("Imported {}", imported.display_name), false)
                }
                Err(err) => controller.toast(format!("Import failed: {err}"), true),
            }
        }
        BackendCommand::LoadModel { model_id, preset } => {
            controller.load_model_in_background(model_id, Some(*preset));
        }
        BackendCommand::UnloadModel(id) => {
            let _ = controller.unload_model(&id).await;
        }
        BackendCommand::UnloadAll => controller.unload_all().await,
        BackendCommand::ClearRequestLogs => controller.clear_logs(),
        BackendCommand::SearchHf(query) => {
            let controller = controller.clone();
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                let res = controller.search_hf(&query).await;
                let _ = event_tx.send(BackendEvent::HfSearchResults(res));
            });
        }
        BackendCommand::FetchHfFiles(repo_id) => {
            let controller = controller.clone();
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                let result = controller.hf_files(&repo_id).await;
                let _ = event_tx.send(BackendEvent::HfRepoFiles { repo_id, result });
            });
        }
        BackendCommand::StartDownload(option) => {
            controller.start_download(*option).await;
        }
        BackendCommand::PauseDownload(id) => controller.pause_download(id),
        BackendCommand::ResumeDownload(id) => controller.resume_download(id),
        BackendCommand::CancelDownload(id) => controller.cancel_download(id),
        BackendCommand::ClearFinishedDownloads => controller.clear_finished_downloads(),
        BackendCommand::InstallRuntime { engine, backend } => {
            controller
                .install_engine_runtime(engine, backend, None, None)
                .await;
        }
        BackendCommand::CheckAppUpdate { force } => {
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                let result = crate::update::check_for_updates(force).await;
                let _ = event_tx.send(BackendEvent::AppUpdateChecked { force, result });
            });
        }
        BackendCommand::InstallAppUpdate(candidate) => {
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                let res = crate::update::download_and_launch_installer(&candidate).await;
                let _ = event_tx.send(BackendEvent::AppUpdateInstallFinished(res));
            });
        }
        BackendCommand::PlaygroundSend {
            endpoint_v1,
            api_key,
            model,
            system_prompt,
            messages,
            temperature,
            max_tokens,
        } => {
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                run_playground_stream(
                    event_tx,
                    endpoint_v1,
                    api_key,
                    model,
                    system_prompt,
                    messages,
                    temperature,
                    max_tokens,
                )
                .await;
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_playground_stream(
    event_tx: mpsc::UnboundedSender<BackendEvent>,
    endpoint_v1: String,
    api_key: Option<String>,
    model: String,
    system_prompt: String,
    messages: Vec<(String, String)>,
    temperature: f32,
    max_tokens: u32,
) {
    let mut payload_msgs = Vec::new();
    if !system_prompt.trim().is_empty() {
        payload_msgs.push(serde_json::json!({
            "role": "system",
            "content": system_prompt
        }));
    }
    for (role, content) in messages {
        payload_msgs.push(serde_json::json!({
            "role": role,
            "content": content
        }));
    }

    let body = serde_json::json!({
        "model": model,
        "messages": payload_msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": true
    });

    let http = reqwest::Client::new();
    let url = format!("{}/chat/completions", endpoint_v1.trim_end_matches('/'));
    let mut req = http.post(&url).json(&body);
    if let Some(key) = api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
        req = req.header("Authorization", format!("Bearer {key}"));
    }

    let started = Instant::now();
    let resp = match req.send().await {
        Ok(r) => r,
        Err(err) => {
            let _ = event_tx.send(BackendEvent::PlaygroundFinished {
                ttft_ms: None,
                tokens_per_sec: None,
                error: Some(format!("Connection failed: {err}")),
            });
            return;
        }
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let _ = event_tx.send(BackendEvent::PlaygroundFinished {
            ttft_ms: None,
            tokens_per_sec: None,
            error: Some(format!("HTTP {status}: {text}")),
        });
        return;
    }

    let mut stream = resp.bytes_stream();
    let mut line_buf = String::new();
    let mut ttft_ms: Option<u64> = None;
    let mut tokens = None;

    while let Some(item) = stream.next().await {
        match item {
            Ok(bytes) => {
                if let Ok(text) = std::str::from_utf8(&bytes) {
                    line_buf.push_str(text);
                    while let Some(pos) = line_buf.find('\n') {
                        let line = line_buf[..pos].trim().to_string();
                        line_buf.drain(..=pos);
                        if let Some(data) = line.strip_prefix("data: ")
                            && data != "[DONE]"
                            && let Ok(val) = serde_json::from_str::<serde_json::Value>(data)
                        {
                            if let Some(error) =
                                val.pointer("/error/message").and_then(|v| v.as_str())
                            {
                                let _ = event_tx.send(BackendEvent::PlaygroundFinished {
                                    ttft_ms,
                                    tokens_per_sec: None,
                                    error: Some(error.into()),
                                });
                                return;
                            }
                            tokens = val
                                .pointer("/usage/completion_tokens")
                                .or_else(|| val.pointer("/timings/predicted_n"))
                                .and_then(|v| v.as_u64())
                                .or(tokens);
                            if let Some(delta) = val
                                .pointer("/choices/0/delta/content")
                                .and_then(serde_json::Value::as_str)
                                && !delta.is_empty()
                            {
                                if ttft_ms.is_none() {
                                    ttft_ms = Some(started.elapsed().as_millis() as u64);
                                }
                                let _ =
                                    event_tx.send(BackendEvent::PlaygroundDelta(delta.to_string()));
                            }
                        }
                    }
                }
            }
            Err(err) => {
                let _ = event_tx.send(BackendEvent::PlaygroundFinished {
                    ttft_ms,
                    tokens_per_sec: None,
                    error: Some(err.to_string()),
                });
                return;
            }
        }
    }

    let total_ms = started.elapsed().as_millis() as u64;
    let gen_ms = total_ms.saturating_sub(ttft_ms.unwrap_or(0)).max(1);
    let tps = tokens.map(|n| (n as f64) / (gen_ms as f64 / 1000.0));

    let _ = event_tx.send(BackendEvent::PlaygroundFinished {
        ttft_ms,
        tokens_per_sec: tps,
        error: None,
    });
}
