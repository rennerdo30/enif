use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use enif_core::{
    AppConfig, BackendPreference, LoadPreset, LocalModel, import_local_gguf, scan_model_directories,
};
use enif_hf::{DownloadManager, DownloadTaskInfo, HfClient, HfGgufOption, HfRepoSummary};
use enif_hw::{HardwareMonitor, HardwareSnapshot};
use enif_runtime::{
    LoadedSlotInfo, RuntimeBinary, RuntimeManager, discover_runtime, install_llama_cpp,
};
use enif_server::{RequestLogEntry, ServerHandle, ServerState, start_server};
use futures_util::StreamExt;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub enum BackendEvent {
    ServerStarted {
        endpoint: String,
    },
    ServerStopped,
    ServerError(String),
    HardwareUpdated(HardwareSnapshot),
    RuntimeDiscovered(Option<RuntimeBinary>),
    RuntimeInstallProgress {
        downloaded: u64,
        total: u64,
        message: String,
    },
    RuntimeInstalled(Result<RuntimeBinary, String>),
    LocalModelsUpdated(Vec<LocalModel>),
    SlotsUpdated(Vec<LoadedSlotInfo>),
    ModelLoadFinished {
        model_id: String,
        result: Result<(), String>,
    },
    RequestLogsUpdated(Vec<RequestLogEntry>),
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
        config: AppConfig,
    },
    LoadModel {
        model: Box<LocalModel>,
        preset: Box<LoadPreset>,
        config: Box<AppConfig>,
    },
    UnloadModel(String),
    UnloadAll,
    ClearRequestLogs,
    SearchHf {
        query: String,
        token: Option<String>,
    },
    FetchHfFiles {
        repo_id: String,
        token: Option<String>,
    },
    StartDownload {
        option: HfGgufOption,
        models_dir: PathBuf,
    },
    PauseDownload(uuid::Uuid),
    ResumeDownload(uuid::Uuid),
    CancelDownload(uuid::Uuid),
    ClearFinishedDownloads,
    InstallRuntime {
        backend: BackendPreference,
        runtime_dir: PathBuf,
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
                    let hw_monitor = Arc::new(Mutex::new(HardwareMonitor::new()));
                    let initial_hw = hw_monitor
                        .lock()
                        .map(|mut m| m.snapshot())
                        .unwrap_or_else(|_| enif_hw::detect_hardware());
                    let initial_models = scan_model_directories(&initial_config.all_model_dirs());
                    let runtime_mgr = RuntimeManager::new();
                    let downloads = DownloadManager::new(HfClient::new(initial_config.hf_token.clone()));
                    let server_state = ServerState::new(
                        initial_config.clone(),
                        initial_models.clone(),
                        initial_hw.clone(),
                        runtime_mgr.clone(),
                    );

                    let _ = event_tx.send(BackendEvent::HardwareUpdated(initial_hw.clone()));
                    let _ = event_tx.send(BackendEvent::LocalModelsUpdated(initial_models));
                    let _ = event_tx.send(BackendEvent::RuntimeDiscovered(discover_runtime(
                        &initial_config,
                        &initial_hw,
                    )));

                    let mut server_handle: Option<ServerHandle> = None;

                    if initial_config.server.auto_start_server {
                        match start_server(
                            server_state.clone(),
                            &initial_config.server.host,
                            initial_config.server.port,
                            initial_config.server.cors_enabled,
                        )
                        .await
                        {
                            Ok(h) => {
                                let endpoint = format!("http://{}/v1", h.bound_addr);
                                server_handle = Some(h);
                                let _ = event_tx.send(BackendEvent::ServerStarted { endpoint });
                            }
                            Err(err) => {
                                let _ = event_tx.send(BackendEvent::ServerError(err.to_string()));
                            }
                        }
                    }

                    // Trigger one non-forced daily update check shortly after launch.
                    {
                        let event_tx = event_tx.clone();
                        tokio::spawn(async move {
                            tokio::time::sleep(Duration::from_secs(3)).await;
                            let result = crate::update::check_for_updates(false).await;
                            let _ = event_tx.send(BackendEvent::AppUpdateChecked {
                                force: false,
                                result,
                            });
                        });
                    }

                    // Periodic telemetry + slot + download + log sync loop.
                    {
                        let event_tx = event_tx.clone();
                        let hw_monitor = Arc::clone(&hw_monitor);
                        let server_state = server_state.clone();
                        let runtime_mgr = runtime_mgr.clone();
                        let downloads = downloads.clone();
                        tokio::spawn(async move {
                            let mut tick = tokio::time::interval(Duration::from_secs(2));
                            let mut prev_completed = 0usize;
                            loop {
                                tick.tick().await;
                                let maybe_snap = hw_monitor.lock().ok().map(|mut mon| mon.snapshot());
                                if let Some(snap) = maybe_snap {
                                    *server_state.hardware.write().await = snap.clone();
                                    let _ = event_tx.send(BackendEvent::HardwareUpdated(snap));
                                }
                                let slots = runtime_mgr.list_slots().await;
                                let _ = event_tx.send(BackendEvent::SlotsUpdated(slots));
                                let logs = server_state.recent_logs();
                                let _ = event_tx.send(BackendEvent::RequestLogsUpdated(logs));
                                let dl_list = downloads.snapshot();
                                let completed_now = dl_list
                                    .iter()
                                    .filter(|d| d.status == enif_hf::DownloadStatus::Completed)
                                    .count();
                                let _ = event_tx.send(BackendEvent::DownloadsUpdated(dl_list));

                                if completed_now > prev_completed {
                                    prev_completed = completed_now;
                                    let cfg = server_state.config.read().await.clone();
                                    let dirs = cfg.all_model_dirs();
                                    let scanned = tokio::task::spawn_blocking(move || {
                                        scan_model_directories(&dirs)
                                    })
                                    .await
                                    .unwrap_or_default();
                                    *server_state.models.write().await = scanned.clone();
                                    let _ = event_tx.send(BackendEvent::LocalModelsUpdated(scanned));
                                }
                            }
                        });
                    }

                    while let Some(cmd) = cmd_rx.recv().await {
                        match cmd {
                            BackendCommand::StartServer(cfg) => {
                                if let Some(h) = server_handle.take() {
                                    h.stop();
                                }
                                *server_state.config.write().await = cfg.clone();
                                server_state
                                    .idle_ttl_secs
                                    .store(cfg.server.idle_ttl_secs, Ordering::Relaxed);
                                match start_server(
                                    server_state.clone(),
                                    &cfg.server.host,
                                    cfg.server.port,
                                    cfg.server.cors_enabled,
                                )
                                .await
                                {
                                    Ok(h) => {
                                        let endpoint = format!("http://{}/v1", h.bound_addr);
                                        server_handle = Some(h);
                                        let _ = event_tx
                                            .send(BackendEvent::ServerStarted { endpoint });
                                    }
                                    Err(err) => {
                                        let _ = event_tx
                                            .send(BackendEvent::ServerError(err.to_string()));
                                    }
                                }
                            }
                            BackendCommand::StopServer => {
                                if let Some(h) = server_handle.take() {
                                    h.stop();
                                }
                                let _ = event_tx.send(BackendEvent::ServerStopped);
                            }
                            BackendCommand::UpdateConfig(cfg) => {
                                let _ = cfg.save();
                                downloads.set_token(cfg.hf_token.clone());
                                server_state
                                    .idle_ttl_secs
                                    .store(cfg.server.idle_ttl_secs, Ordering::Relaxed);
                                *server_state.config.write().await = cfg.clone();
                                let hw = server_state.hardware.read().await.clone();
                                let _ = event_tx
                                    .send(BackendEvent::RuntimeDiscovered(discover_runtime(
                                        &cfg, &hw,
                                    )));
                            }
                            BackendCommand::RescanModels(cfg) => {
                                let dirs = cfg.all_model_dirs();
                                let models = tokio::task::spawn_blocking(move || {
                                    scan_model_directories(&dirs)
                                })
                                .await
                                .unwrap_or_default();
                                *server_state.models.write().await = models.clone();
                                let _ = event_tx.send(BackendEvent::LocalModelsUpdated(models));
                            }
                            BackendCommand::ImportModel {
                                source,
                                copy,
                                config,
                            } => {
                                let models_dir = config.models_dir.clone();
                                let res = tokio::task::spawn_blocking(move || {
                                    import_local_gguf(&source, &models_dir, copy)
                                })
                                .await;
                                match res {
                                    Ok(Ok(imported)) => {
                                        let mut cfg = config;
                                        if !copy
                                            && let Some(parent) = imported.path.parent()
                                            && !cfg.all_model_dirs().contains(&parent.to_path_buf())
                                        {
                                            cfg.extra_model_dirs.push(parent.to_path_buf());
                                            let _ = cfg.save();
                                            *server_state.config.write().await = cfg.clone();
                                        }
                                        let dirs = cfg.all_model_dirs();
                                        let models = tokio::task::spawn_blocking(move || {
                                            scan_model_directories(&dirs)
                                        })
                                        .await
                                        .unwrap_or_default();
                                        *server_state.models.write().await = models.clone();
                                        let _ =
                                            event_tx.send(BackendEvent::LocalModelsUpdated(models));
                                        let _ = event_tx.send(BackendEvent::Toast {
                                            message: format!("Imported {}", imported.display_name),
                                            is_error: false,
                                        });
                                    }
                                    Ok(Err(err)) => {
                                        let _ = event_tx.send(BackendEvent::Toast {
                                            message: format!("Import failed: {err}"),
                                            is_error: true,
                                        });
                                    }
                                    Err(err) => {
                                        let _ = event_tx.send(BackendEvent::Toast {
                                            message: format!("Import task error: {err}"),
                                            is_error: true,
                                        });
                                    }
                                }
                            }
                            BackendCommand::LoadModel {
                                model,
                                preset,
                                config,
                            } => {
                                let runtime_mgr = runtime_mgr.clone();
                                let server_state = server_state.clone();
                                let event_tx = event_tx.clone();
                                tokio::spawn(async move {
                                    let hw = server_state.hardware.read().await.clone();
                                    let res = runtime_mgr
                                        .load_model(&model, *preset, &config, &hw)
                                        .await
                                        .map(|_| ())
                                        .map_err(|e| e.to_string());
                                    let slots = runtime_mgr.list_slots().await;
                                    let _ = event_tx.send(BackendEvent::SlotsUpdated(slots));
                                    let _ = event_tx.send(BackendEvent::ModelLoadFinished {
                                        model_id: model.id,
                                        result: res,
                                    });
                                });
                            }
                            BackendCommand::UnloadModel(id) => {
                                let _ = runtime_mgr.unload_model(&id).await;
                                let slots = runtime_mgr.list_slots().await;
                                let _ = event_tx.send(BackendEvent::SlotsUpdated(slots));
                            }
                            BackendCommand::UnloadAll => {
                                runtime_mgr.unload_all().await;
                                let _ = event_tx.send(BackendEvent::SlotsUpdated(Vec::new()));
                            }
                            BackendCommand::ClearRequestLogs => {
                                server_state.clear_logs();
                                let _ = event_tx.send(BackendEvent::RequestLogsUpdated(Vec::new()));
                            }
                            BackendCommand::SearchHf { query, token } => {
                                let event_tx = event_tx.clone();
                                tokio::spawn(async move {
                                    let client = HfClient::new(token);
                                    let res = client
                                        .search_gguf_models(&query, 20)
                                        .await
                                        .map_err(|e| e.to_string());
                                    let _ = event_tx.send(BackendEvent::HfSearchResults(res));
                                });
                            }
                            BackendCommand::FetchHfFiles { repo_id, token } => {
                                let event_tx = event_tx.clone();
                                tokio::spawn(async move {
                                    let client = HfClient::new(token);
                                    let res = client
                                        .list_gguf_files(&repo_id)
                                        .await
                                        .map_err(|e| e.to_string());
                                    let _ = event_tx.send(BackendEvent::HfRepoFiles {
                                        repo_id,
                                        result: res,
                                    });
                                });
                            }
                            BackendCommand::StartDownload { option, models_dir } => {
                                downloads.start_download(option, models_dir);
                                let _ = event_tx
                                    .send(BackendEvent::DownloadsUpdated(downloads.snapshot()));
                            }
                            BackendCommand::PauseDownload(id) => {
                                downloads.pause(id);
                                let _ = event_tx
                                    .send(BackendEvent::DownloadsUpdated(downloads.snapshot()));
                            }
                            BackendCommand::ResumeDownload(id) => {
                                downloads.resume(id);
                                let _ = event_tx
                                    .send(BackendEvent::DownloadsUpdated(downloads.snapshot()));
                            }
                            BackendCommand::CancelDownload(id) => {
                                downloads.cancel(id);
                                let _ = event_tx
                                    .send(BackendEvent::DownloadsUpdated(downloads.snapshot()));
                            }
                            BackendCommand::ClearFinishedDownloads => {
                                downloads.clear_finished();
                                let _ = event_tx
                                    .send(BackendEvent::DownloadsUpdated(downloads.snapshot()));
                            }
                            BackendCommand::InstallRuntime {
                                backend,
                                runtime_dir,
                            } => {
                                let event_tx = event_tx.clone();
                                tokio::spawn(async move {
                                    let res = install_llama_cpp(
                                        backend,
                                        &runtime_dir,
                                        |downloaded, total, msg| {
                                            let _ = event_tx.send(
                                                BackendEvent::RuntimeInstallProgress {
                                                    downloaded,
                                                    total,
                                                    message: msg.to_string(),
                                                },
                                            );
                                        },
                                    )
                                    .await
                                    .map_err(|e| e.to_string());
                                    let _ = event_tx.send(BackendEvent::RuntimeInstalled(res));
                                });
                            }
                            BackendCommand::CheckAppUpdate { force } => {
                                let event_tx = event_tx.clone();
                                tokio::spawn(async move {
                                    let result = crate::update::check_for_updates(force).await;
                                    let _ = event_tx.send(BackendEvent::AppUpdateChecked {
                                        force,
                                        result,
                                    });
                                });
                            }
                            BackendCommand::InstallAppUpdate(candidate) => {
                                let event_tx = event_tx.clone();
                                tokio::spawn(async move {
                                    let res =
                                        crate::update::download_and_launch_installer(&candidate)
                                            .await;
                                    let _ =
                                        event_tx.send(BackendEvent::AppUpdateInstallFinished(res));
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

                    if let Some(h) = server_handle.take() {
                        h.stop();
                    }
                    runtime_mgr.unload_all().await;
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
    let mut token_chunks = 0u64;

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
                            && let Some(delta) = val
                                .pointer("/choices/0/delta/content")
                                .and_then(serde_json::Value::as_str)
                            && !delta.is_empty()
                        {
                            if ttft_ms.is_none() {
                                ttft_ms = Some(started.elapsed().as_millis() as u64);
                            }
                            token_chunks += 1;
                            let _ = event_tx.send(BackendEvent::PlaygroundDelta(delta.to_string()));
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
    let tps = (token_chunks > 0).then(|| (token_chunks as f64) / (gen_ms as f64 / 1000.0));

    let _ = event_tx.send(BackendEvent::PlaygroundFinished {
        ttft_ms,
        tokens_per_sec: tps,
        error: None,
    });
}
