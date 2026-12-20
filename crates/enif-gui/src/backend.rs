use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use enif_core::{
    AppConfig, BackendPreference, LoadPreset, LocalModel, ModelEngine, QuantPlanEstimate,
};
use enif_hf::{
    DownloadTaskInfo, HfGgufOption, HfRepoSearchResult, HfSafetensorsRepoInfo, HfSearchDirection,
    HfSearchFormat, HfSearchSort,
};
use enif_hw::HardwareSnapshot;
use enif_runtime::{
    ConverterInstallStatus, ConverterToolKind, ConverterToolsStatus, LoadedSlotInfo, RuntimeBinary,
    SchedulerSnapshot,
};
use enif_server::auth::AuthService;
use enif_server::converter::{ConvertJobStatus, ConvertPhase, ConvertRequest};
use enif_server::tuner::{TunePhase, TuneStatus, Tuner};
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
    HfSearchDetailedResults(Result<Vec<HfRepoSearchResult>, String>),
    HfRepoFiles {
        repo_id: String,
        result: Result<Vec<HfGgufOption>, String>,
    },
    DownloadsUpdated(Vec<DownloadTaskInfo>),
    ConverterToolsUpdated(Box<ConverterToolsStatus>),
    ConverterInstallUpdated(ConverterInstallStatus),
    ConvertJobUpdated(Option<ConvertJobStatus>),
    ConvertHfInspected(Result<HfSafetensorsRepoInfo, String>),
    ConvertPlanEstimated(Result<QuantPlanEstimate, String>),
    TuneUpdated(Option<TuneStatus>),
    Statistics(
        Box<enif_server::usage::StatsReport>,
        Vec<(u64, String, String)>,
    ),
    Cluster(enif_server::cluster::ClusterView),
    PlaygroundImage(Vec<u8>),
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
    Statistics(enif_server::usage::StatsRange),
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
    SearchHfDetailed {
        query: String,
        format: HfSearchFormat,
        sort: HfSearchSort,
        direction: HfSearchDirection,
        #[allow(dead_code)]
        limit: usize,
    },
    FetchHfFiles(String),
    InstallConverterTool(ConverterToolKind),
    InspectConvertHf {
        repo: String,
        revision: Option<String>,
    },
    PlanConvert(Box<ConvertRequest>),
    StartConvert(Box<ConvertRequest>),
    CancelConvert,
    StartTune(String),
    StopTune,
    ApplyTune(usize),
    StartDownload(Box<HfGgufOption>),
    PauseDownload(uuid::Uuid),
    ResumeDownload(uuid::Uuid),
    CancelDownload(uuid::Uuid),
    ClearFinishedDownloads,
    InstallRuntime {
        engine: ModelEngine,
        backend: BackendPreference,
    },
    RollbackRuntime {
        engine: ModelEngine,
        backend: BackendPreference,
    },
    CheckAppUpdate {
        force: bool,
    },
    InstallAppUpdate(enif_update::Candidate),
    ModelCheck {
        endpoint: String,
        key: Option<String>,
        model: String,
        task: &'static str,
        input: String,
        documents: String,
        file: Option<PathBuf>,
        sample: bool,
    },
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
    last_convert_toast: Option<(String, ConvertPhase)>,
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
            ControlEvent::Cluster(view) => BackendEvent::Cluster(view),
            ControlEvent::ConverterTools(tools) => {
                BackendEvent::ConverterToolsUpdated(Box::new(tools))
            }
            ControlEvent::ConverterInstall(status) => {
                if let Some(err) = status.error.clone() {
                    let _ = self.event_tx.send(BackendEvent::Toast {
                        message: format!("Converter install failed: {err}"),
                        is_error: true,
                    });
                }
                BackendEvent::ConverterInstallUpdated(status)
            }
            ControlEvent::Convert(status) => {
                let key = (status.id.to_string(), status.phase);
                if matches!(
                    status.phase,
                    ConvertPhase::Done | ConvertPhase::Failed | ConvertPhase::Cancelled
                ) && self.last_convert_toast.as_ref() != Some(&key)
                {
                    let (message, is_error) = match status.phase {
                        ConvertPhase::Done => (
                            format!("Conversion finished: {}", status.target_label),
                            false,
                        ),
                        ConvertPhase::Cancelled => (
                            format!("Conversion cancelled: {}", status.target_label),
                            false,
                        ),
                        ConvertPhase::Failed => {
                            let err = status
                                .error
                                .clone()
                                .unwrap_or_else(|| "unknown error".to_string());
                            (format!("Conversion failed: {err}"), true)
                        }
                        _ => (String::new(), false),
                    };
                    if !message.is_empty() {
                        self.last_convert_toast = Some(key);
                        let _ = self
                            .event_tx
                            .send(BackendEvent::Toast { message, is_error });
                    }
                }
                BackendEvent::ConvertJobUpdated(Some(status))
            }
            ControlEvent::ConfigChanged => return,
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
                    let tuner = Arc::new(Tuner::default());
                    let mut control_rx = controller.subscribe();
                    controller.spawn_background_tasks();

                    let snapshot = controller.snapshot().await;
                    let _ = event_tx.send(BackendEvent::Cluster(snapshot.cluster));
                    let _ =
                        event_tx.send(BackendEvent::HardwareUpdated(Box::new(snapshot.hardware)));
                    let _ = event_tx.send(BackendEvent::LocalModelsUpdated(snapshot.models));
                    let _ = event_tx.send(BackendEvent::RuntimeDiscovered(snapshot.runtime));
                    let _ = event_tx.send(BackendEvent::RuntimesDiscovered(snapshot.runtimes));
                    let _ = event_tx.send(BackendEvent::ConverterToolsUpdated(Box::new(
                        snapshot.converter_tools,
                    )));
                    let _ = event_tx.send(BackendEvent::ConverterInstallUpdated(
                        snapshot.converter_install,
                    ));
                    let _ = event_tx.send(BackendEvent::ConvertJobUpdated(snapshot.convert));

                    {
                        let mut mapper = EventMapper {
                            event_tx: event_tx.clone(),
                            install_finished_engine: None,
                            last_convert_toast: None,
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
                        handle_command(&controller, &tuner, &event_tx, cmd).await;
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
    tuner: &Arc<Tuner>,
    event_tx: &mpsc::UnboundedSender<BackendEvent>,
    cmd: BackendCommand,
) {
    match cmd {
        BackendCommand::StartServer(cfg) => {
            let _ = controller.start_gateway(Some(cfg)).await;
        }
        BackendCommand::StopServer => controller.stop_gateway().await,
        BackendCommand::Statistics(range) => {
            let report = controller.state().usage.report(range);
            let _ = event_tx.send(BackendEvent::Statistics(
                Box::new(report),
                controller.state().scheduler.history(),
            ));
        }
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
        BackendCommand::SearchHfDetailed {
            query,
            format,
            sort,
            direction,
            limit: _,
        } => {
            let controller = controller.clone();
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                let res = controller
                    .search_hf_detailed(&query, format, sort, direction)
                    .await;
                let _ = event_tx.send(BackendEvent::HfSearchDetailedResults(res));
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
        BackendCommand::InstallConverterTool(kind) => {
            let controller = controller.clone();
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                match controller.install_converter_tool(kind).await {
                    Ok(true) => {}
                    Ok(false) => {
                        let _ = event_tx.send(BackendEvent::Toast {
                            message: "A converter tool installation is already running".to_string(),
                            is_error: true,
                        });
                    }
                    Err(err) => {
                        let _ = event_tx.send(BackendEvent::Toast {
                            message: format!("Converter install failed: {err}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        BackendCommand::InspectConvertHf { repo, revision } => {
            let controller = controller.clone();
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                let res = controller
                    .inspect_safetensors_repo(&repo, revision.as_deref())
                    .await;
                let _ = event_tx.send(BackendEvent::ConvertHfInspected(res));
            });
        }
        BackendCommand::PlanConvert(req) => {
            let controller = controller.clone();
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                let res = controller
                    .converter()
                    .plan(&controller, &req)
                    .await
                    .map_err(|e| e.to_string());
                let _ = event_tx.send(BackendEvent::ConvertPlanEstimated(res));
            });
        }
        BackendCommand::StartConvert(req) => {
            let controller = controller.clone();
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                match controller.converter().start(controller.clone(), *req).await {
                    Ok(status) => {
                        let _ = event_tx.send(BackendEvent::ConvertJobUpdated(Some(status)));
                    }
                    Err(err) => {
                        let _ = event_tx.send(BackendEvent::Toast {
                            message: format!("Conversion failed to start: {err}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        BackendCommand::CancelConvert => {
            controller.converter().cancel(controller);
        }
        BackendCommand::StartTune(model_id) => {
            let controller = controller.clone();
            let tuner = Arc::clone(tuner);
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                match tuner.start(controller.state(), &model_id).await {
                    Ok(status) => {
                        let _ = event_tx.send(BackendEvent::TuneUpdated(Some(status)));
                        loop {
                            tokio::time::sleep(Duration::from_millis(500)).await;
                            let current = tuner.status();
                            let running = current
                                .as_ref()
                                .is_some_and(|s| s.phase == TunePhase::Running);
                            let _ = event_tx.send(BackendEvent::TuneUpdated(current));
                            if !running {
                                break;
                            }
                        }
                    }
                    Err(err) => {
                        let _ = event_tx.send(BackendEvent::Toast {
                            message: format!("Auto-tune failed to start: {err}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        BackendCommand::StopTune => {
            tuner.stop();
            let _ = event_tx.send(BackendEvent::TuneUpdated(tuner.status()));
        }
        BackendCommand::ApplyTune(index) => {
            let controller = controller.clone();
            let tuner = Arc::clone(tuner);
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                match tuner.trial_preset(index) {
                    Ok((model_id, preset)) => {
                        match controller.set_model_preset(&model_id, Some(preset)).await {
                            Ok(()) => {
                                let _ = event_tx.send(BackendEvent::Toast {
                                    message: "Applied auto-tune preset".to_string(),
                                    is_error: false,
                                });
                            }
                            Err(err) => {
                                let _ = event_tx.send(BackendEvent::Toast {
                                    message: format!("Failed to save preset: {err}"),
                                    is_error: true,
                                });
                            }
                        }
                    }
                    Err(err) => {
                        let _ = event_tx.send(BackendEvent::Toast {
                            message: err.to_string(),
                            is_error: true,
                        });
                    }
                }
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
        BackendCommand::RollbackRuntime { engine, backend } => {
            let controller = controller.clone();
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                match controller.rollback_engine_runtime(engine, backend).await {
                    Ok(tag) => {
                        let _ = event_tx.send(BackendEvent::Toast {
                            message: format!("Rolled {} back to {tag}", engine.label()),
                            is_error: false,
                        });
                    }
                    Err(err) => {
                        let _ = event_tx.send(BackendEvent::Toast {
                            message: err,
                            is_error: true,
                        });
                    }
                }
            });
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
        BackendCommand::ModelCheck {
            endpoint,
            key,
            model,
            task,
            input,
            documents,
            file,
            sample,
        } => {
            let tx = event_tx.clone();
            tokio::spawn(async move {
                let started = Instant::now();
                let result =
                    check_model(&endpoint, key, model, task, input, documents, file, sample).await;
                let error = match result {
                    Ok((summary, image)) => {
                        if let Some(data) = image {
                            let _ = tx.send(BackendEvent::PlaygroundImage(data));
                        }
                        let _ = tx.send(BackendEvent::PlaygroundDelta(format!(
                            "{} ms · {summary}",
                            started.elapsed().as_millis()
                        )));
                        None
                    }
                    Err(err) => Some(err),
                };
                let _ = tx.send(BackendEvent::PlaygroundFinished {
                    ttft_ms: None,
                    tokens_per_sec: None,
                    error,
                });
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

#[cfg(test)]
#[tokio::test]
async fn playground_checks_use_inference_endpoints() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    for (task, path, json) in [
        (
            "chat",
            "chat/completions",
            r#"{"choices":[{"message":{"content":"ok"}}]}"#,
        ),
        (
            "embeddings",
            "embeddings",
            r#"{"data":[{"embedding":[0.5,0.2]}]}"#,
        ),
        ("rerank", "rerank", r#"{"results":[{"index":0}]}"#),
        ("audio", "audio/transcriptions", r#"{"text":""}"#),
        ("speech", "audio/speech", ""),
        (
            "images",
            "images/generations",
            r#"{"data":[{"b64_json":"iVBORw0KGgo="}]}"#,
        ),
    ] {
        // A speech model answers with a WAV file instead of JSON.
        let body = if task == "speech" {
            silent_wav()
        } else {
            json.as_bytes().to_vec()
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = vec![0; 65536];
            let mut n = 0;
            loop {
                let count = stream.read(&mut buf[n..]).await.unwrap();
                assert!(count > 0);
                n += count;
                if let Some(end) = buf[..n].windows(4).position(|v| v == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&buf[..end]);
                    let len = headers
                        .lines()
                        .find_map(|s| s.strip_prefix("content-length: "))
                        .unwrap()
                        .parse::<usize>()
                        .unwrap();
                    if n >= end + 4 + len {
                        break;
                    }
                }
            }
            let request = String::from_utf8_lossy(&buf[..n]);
            assert!(request.starts_with(&format!("POST /v1/{path} ")));
            if task == "audio" {
                assert!(request.contains("RIFF") && request.contains("sample.wav"));
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(head.as_bytes()).await.unwrap();
            stream.write_all(&body).await.unwrap();
        });
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            check_model(
                &endpoint,
                None,
                "test".into(),
                task,
                "apple".into(),
                "fruit\ntrain".into(),
                None,
                true,
            ),
        )
        .await
        .unwrap();
        server.await.unwrap();
        assert!(result.is_ok(), "{task}: {result:?}");
    }
}

use enif_server::silent_wav;

/// Returns true only when `url` targets a loopback host (`127.0.0.1`, `localhost`, `::1`, or
/// `0.0.0.0`). Used to guard sending the local-admin token so it can never leak off-box.
pub(crate) fn is_loopback_url(url: &str) -> bool {
    let trimmed = url.trim();
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return false;
    };
    if !matches!(
        scheme.to_ascii_lowercase().as_str(),
        "http" | "https" | "ws" | "wss"
    ) {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or("");
    let host = if let Some(after_open) = host_port.strip_prefix('[') {
        let Some((ipv6, tail)) = after_open.split_once(']') else {
            return false;
        };
        if !tail.is_empty() && !tail.starts_with(':') {
            return false;
        }
        ipv6
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1" | "0.0.0.0"
    )
}

fn read_local_admin_token() -> Option<String> {
    let path = enif_core::default_data_dir().join("local-admin.token");
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Resolves the bearer token for Playground requests: explicit `api_key` wins; otherwise, when
/// targeting a loopback URL, falls back to `local-admin.token` in the data directory.
pub(crate) fn resolve_playground_token(endpoint: &str, api_key: Option<&str>) -> Option<String> {
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        return Some(key.to_string());
    }
    if is_loopback_url(endpoint) {
        return read_local_admin_token();
    }
    None
}

#[cfg(test)]
#[test]
fn playground_loopback_detection() {
    for ok in [
        "http://127.0.0.1:1234/v1",
        "https://127.0.0.1/v1",
        "http://localhost:1234/v1",
        "http://LOCALHOST:8080/v1",
        "http://[::1]:1234/v1",
        "http://[::1]/v1",
        "http://0.0.0.0:1234/v1",
        "ws://127.0.0.1:1234/v1/realtime",
        "http://user:pass@localhost:1234/v1",
    ] {
        assert!(is_loopback_url(ok), "expected loopback for {ok}");
    }
    for bad in [
        "http://192.168.1.5:1234/v1",
        "http://10.0.0.1:1234/v1",
        "https://api.example.com/v1",
        "http://127.0.0.1.evil.com:1234/v1",
        "http://localhost.evil.com/v1",
        "http://notlocalhost/v1",
        "http://[::2]:1234/v1",
        "http://[::1]evil/v1",
        "ftp://127.0.0.1/v1",
        "127.0.0.1:1234/v1",
        "",
    ] {
        assert!(!is_loopback_url(bad), "expected non-loopback for {bad}");
    }
    assert_eq!(
        resolve_playground_token("https://api.example.com/v1", Some("  my-key  ")),
        Some("my-key".to_string())
    );
    assert_eq!(
        resolve_playground_token("https://api.example.com/v1", None),
        None
    );
    assert_eq!(
        resolve_playground_token("https://api.example.com/v1", Some("   ")),
        None
    );
}

#[allow(clippy::too_many_arguments)]
async fn check_model(
    endpoint: &str,
    key: Option<String>,
    model: String,
    task: &str,
    input: String,
    documents: String,
    file: Option<PathBuf>,
    sample: bool,
) -> Result<(String, Option<Vec<u8>>), String> {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use reqwest::multipart::{Form, Part};
    use serde_json::{Value, json};
    let suffix = match task {
        "audio" => "audio/transcriptions",
        "speech" => "audio/speech",
        "images" => "images/generations",
        "embeddings" => "embeddings",
        "rerank" => "rerank",
        _ => "chat/completions",
    };
    let client = reqwest::Client::new();
    let mut req = client
        .post(format!("{}/{suffix}", endpoint.trim_end_matches('/')))
        .timeout(Duration::from_secs(180));
    if let Some(token) = resolve_playground_token(endpoint, key.as_deref()) {
        req = req.bearer_auth(token);
    }
    let request=match task{
        "audio"=>{
            let part=if let Some(path)=file{
                if tokio::fs::metadata(&path).await.map_err(|e|e.to_string())?.len()>=64*1024*1024{return Err("Audio must be smaller than 64 MiB".into())}
                Part::file(path).await.map_err(|e|e.to_string())?
            }else{Part::bytes(silent_wav()).file_name("sample.wav")};
            req.multipart(Form::new().text("model",model).text("response_format","verbose_json").part("file",part))
        }
        "images"=>req.json(&json!({"model":model,"prompt":input,"size":if sample{"256x256"}else{"512x512"},"n":1,"response_format":"b64_json"})),
        "rerank"=>req.json(&json!({"model":model,"query":input,"documents":documents.lines().filter(|s| !s.trim().is_empty()).collect::<Vec<_>>()})),
        "embeddings"|"speech"=>req.json(&json!({"model":model,"input":input})),
        _=>req.json(&json!({"model":model,"messages":[{"role":"user","content":input}],"max_tokens":16}))
    };
    let response = request.send().await.map_err(|e| e.to_string())?;
    let status = response.status();
    if task == "speech" && status.is_success() {
        let data = response.bytes().await.map_err(|e| e.to_string())?.to_vec();
        let seconds = enif_server::wav_seconds(&data)
            .ok_or_else(|| "No usable result returned by the model".to_owned())?;
        return Ok((
            format!("{seconds:.1} s of speech ready to save"),
            Some(data),
        ));
    }
    let value = response
        .json::<Value>()
        .await
        .map_err(|e| format!("{status} · {e}"))?;
    if !status.is_success() || !value["error"].is_null() {
        return Err(format!("{status} · {}", value["error"]));
    }
    let invalid = || "No usable result returned by the model".to_owned();
    let text = match task {
        "images" => {
            let data = STANDARD
                .decode(value["data"][0]["b64_json"].as_str().ok_or_else(invalid)?)
                .map_err(|e| e.to_string())?;
            if !data.starts_with(b"\x89PNG\r\n\x1a\n") {
                return Err(invalid());
            }
            return Ok(("Image ready to save".into(), Some(data)));
        }
        "audio" => value["text"]
            .as_str()
            .map(|s| {
                if s.is_empty() {
                    "No speech detected"
                } else {
                    s
                }
            })
            .ok_or_else(invalid)?
            .to_owned(),
        "embeddings" => {
            let v = value["data"][0]["embedding"]
                .as_array()
                .filter(|v| !v.is_empty())
                .ok_or_else(invalid)?;
            format!("{} dimensions · {}", v.len(), json!(&v[..v.len().min(12)]))
        }
        "rerank" => value
            .get("results")
            .filter(|v| v.is_array())
            .ok_or_else(invalid)?
            .to_string(),
        _ => value
            .pointer("/choices/0/message")
            .ok_or_else(invalid)?
            .to_string(),
    };
    Ok((text, None))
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
        "stream": true,
        "stream_options":{"include_usage":true}
    });

    let http = reqwest::Client::new();
    let url = format!("{}/chat/completions", endpoint_v1.trim_end_matches('/'));
    let mut req = http.post(&url).json(&body);
    if let Some(token) = resolve_playground_token(&endpoint_v1, api_key.as_deref()) {
        req = req.header("Authorization", format!("Bearer {token}"));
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
