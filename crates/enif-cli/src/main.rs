mod accounts;
mod convert;
mod service;
mod tune;

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand, ValueEnum};
use enif_core::{
    AppConfig, BackendPreference, KvCacheQuant, ModelEngine, MoeDirectIoMode, MoeOffloadMode,
    RuntimeChannel, estimate_model_vram, format_bytes, format_params, scan_model_directories,
};
use enif_hf::{HfClient, download_option_blocking};
use enif_hw::detect_hardware;
use enif_runtime::{discover_all_runtimes, install_engine_runtime, rollback_engine_runtime};
use enif_server::auth::AuthService;
use enif_server::{Controller, ControllerOptions, EnifStatusResponse};
use tracing_subscriber::Layer as _;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// Rotated daily log files kept in `<data dir>/logs` by `enif serve`.
const MAX_LOG_FILES: usize = 14;
const HEALTH_TIMEOUT_SECS: u64 = 4;
/// How long `enif pull` waits for a running server to rescan its model folders.
const RESCAN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);
const DEFAULT_LOG_FILTER: &str = "enif=info,enif_server=info,enif_runtime=info,warn";

#[derive(Debug, Parser)]
#[command(
    name = "enif",
    version,
    about = "Server-first local AI model host and manager (OpenAI-compatible API + GGUF manager)"
)]
struct Cli {
    /// Base URL of a running Enif server for control commands (`ps`, `load`, `unload`).
    #[arg(long, global = true, env = "ENIF_SERVER_URL")]
    server_url: Option<String>,

    /// API key for control commands against a server with accounts (`enif apikey create`).
    #[arg(long, global = true, env = "ENIF_API_KEY", hide_env_values = true)]
    api_key: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run the local OpenAI-compatible HTTP server in the foreground.
    Serve {
        #[arg(long)]
        host: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        cors: Option<bool>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        jit: Option<bool>,
        #[arg(long)]
        idle_ttl: Option<u64>,
        /// Optional model ID to pre-load on startup.
        #[arg(long)]
        model: Option<String>,
    },
    /// List locally available GGUF models with metadata and VRAM fit.
    Ls {
        /// Optional extra directory to scan.
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Show currently loaded model slots on the running Enif server.
    Ps,
    /// Load a local model into a server slot.
    Load {
        model: String,
        #[arg(long)]
        gpu_layers: Option<u32>,
        #[arg(long)]
        ctx: Option<u32>,
        #[arg(long)]
        kv_quant: Option<CliKvQuant>,
        #[arg(long)]
        no_flash_attention: bool,
        /// MoE expert offload mode (`auto`, `off`, `all-cpu`, `first-n`).
        #[arg(long, value_enum)]
        moe_offload: Option<CliMoeOffload>,
        /// Number of leading MoE layers to offload to CPU when `--moe-offload first-n` (`-ncmoe`).
        #[arg(long)]
        moe_cpu_layers: Option<u32>,
        /// VRAM MoE expert LRU cache budget in MiB (`--moe-cache-mib`; `0` disables).
        #[arg(long)]
        moe_cache_mib: Option<u32>,
        /// Fraction (`0.0..=1.0`) of MoE cache misses computed on CPU (`--moe-cache-cpu-share`).
        #[arg(long)]
        moe_cache_cpu_share: Option<f32>,
        /// Direct I/O NVMe streaming policy (`auto`, `on`, `off`) for `LLAMA_MOE_CACHE_DIRECT_IO`.
        #[arg(long, value_enum)]
        moe_direct_io: Option<CliMoeDirectIo>,
        /// VRAM budget in MiB for permanently pinned hot MoE experts (`--moe-pin-mib`, Enif fork; `0` disables).
        #[arg(long)]
        moe_pin_mib: Option<u32>,
        /// Tokens observed before freezing online-learned pinned experts (`--moe-pin-warmup`, Enif fork).
        #[arg(long)]
        moe_pin_warmup: Option<u32>,
        /// Record per-layer MoE expert usage counts (`--moe-expert-stats`, Enif fork).
        #[arg(long)]
        moe_expert_stats: bool,
    },
    /// Unload a loaded model slot (or all slots) to release VRAM.
    Unload {
        model: Option<String>,
        #[arg(long)]
        all: bool,
    },
    /// Find faster load settings for a model by measuring them on the running server.
    ///
    /// Loads the model several times (micro-batch sizes; for MoE models also expert layers in
    /// RAM and the expert cache), measures prompt and reply speed, and lists the results. Needs an
    /// idle server: the run stops when other requests arrive. Examples:
    /// `enif tune qwen3-30b`, `enif tune qwen3-30b --apply best`, `enif tune --apply 3`.
    Tune {
        /// Model to tune: its id or a unique part of it.
        model: Option<String>,
        /// Show the current or last run.
        #[arg(long, conflicts_with_all = ["stop", "apply"])]
        status: bool,
        /// Stop the running run.
        #[arg(long, conflicts_with = "apply")]
        stop: bool,
        /// Save a result as the model's preset: `best`, `replies`, `prompts` or a result number.
        /// Together with a model, the result is saved when the run finishes.
        #[arg(long, value_name = "CHOICE")]
        apply: Option<String>,
    },
    /// Quantize a local GGUF model on the running server.
    Quantize(convert::QuantizeArgs),
    /// Convert Safetensors models to GGUF or MLX, or manage converter tools.
    Convert {
        #[command(subcommand)]
        action: convert::ConvertAction,
    },
    /// Search Hugging Face Hub for GGUF model repositories.
    Search {
        query: String,
        #[arg(long, default_value_t = 12)]
        limit: usize,
    },
    /// Download a GGUF model from Hugging Face Hub with resume and SHA256 verification.
    Pull {
        /// Repository ID (e.g. `bartowski/Llama-3.2-3B-Instruct-GGUF`).
        repo: String,
        /// Desired quantization (e.g. `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`).
        #[arg(long)]
        quant: Option<String>,
    },
    /// Show detected CPUs, RAM, GPUs, VRAM telemetry, and recommended backend.
    Hw,
    /// Exit 0 when the server answers its health check (for containers and monitoring).
    Health,
    /// Manage the llama.cpp inference runtime binaries.
    Runtime {
        #[command(subcommand)]
        action: RuntimeAction,
    },
    /// Manage web UI / API accounts (works while the server runs).
    User {
        #[command(subcommand)]
        action: accounts::UserAction,
    },
    /// Manage API keys for /v1 clients and automation.
    Apikey {
        #[command(subcommand)]
        action: accounts::KeyAction,
    },
    /// Run Enif as a background service (systemd on Linux, launchd on macOS).
    Service {
        #[command(subcommand)]
        action: service::ServiceAction,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliEngine {
    Llama,
    Whisper,
    Sd,
    Onnx,
}

impl From<CliEngine> for ModelEngine {
    fn from(value: CliEngine) -> Self {
        match value {
            CliEngine::Llama => Self::LlamaCpp,
            CliEngine::Whisper => Self::WhisperCpp,
            CliEngine::Sd => Self::StableDiffusionCpp,
            CliEngine::Onnx => Self::Onnx,
        }
    }
}

#[derive(Debug, Subcommand)]
enum RuntimeAction {
    /// Inspect discovered runtime binaries (llama.cpp, whisper.cpp, stable-diffusion.cpp, ONNX Runtime).
    Status,
    /// Download and install a prebuilt runtime engine for this OS & GPU.
    Install {
        /// Inference engine to install (`llama`, `whisper`, `sd`, or `onnx`).
        #[arg(long, value_enum, default_value_t = CliEngine::Llama)]
        engine: CliEngine,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
        /// Release channel for llama.cpp (`official` = ggml-org/llama.cpp, `enif-fork` = rennerdo30/llama.cpp).
        #[arg(long, value_enum)]
        channel: Option<CliRuntimeChannel>,
        /// Build tag to install (e.g. b13171, enif-b1, or v1.32.0); default: pinned build, else newest.
        #[arg(long)]
        build: Option<String>,
    },
    /// Switch back to the build that was active before the last install.
    Rollback {
        /// Inference engine to roll back (`llama`, `whisper`, `sd`, or `onnx`).
        #[arg(long, value_enum, default_value_t = CliEngine::Llama)]
        engine: CliEngine,
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliRuntimeChannel {
    Official,
    #[value(alias = "enif_fork")]
    EnifFork,
}

impl From<CliRuntimeChannel> for RuntimeChannel {
    fn from(value: CliRuntimeChannel) -> Self {
        match value {
            CliRuntimeChannel::Official => Self::Official,
            CliRuntimeChannel::EnifFork => Self::EnifFork,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBackend {
    Auto,
    Cuda,
    Vulkan,
    Rocm,
    Metal,
    Cpu,
}

impl From<CliBackend> for BackendPreference {
    fn from(value: CliBackend) -> Self {
        match value {
            CliBackend::Auto => Self::Auto,
            CliBackend::Cuda => Self::Cuda,
            CliBackend::Vulkan => Self::Vulkan,
            CliBackend::Rocm => Self::Rocm,
            CliBackend::Metal => Self::Metal,
            CliBackend::Cpu => Self::Cpu,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliKvQuant {
    F16,
    /// Also accepted as `q8_0`, the spelling of `config.toml` and llama.cpp.
    #[value(alias = "q8_0")]
    Q8_0,
    #[value(alias = "q4_0")]
    Q4_0,
}

impl From<CliKvQuant> for KvCacheQuant {
    fn from(value: CliKvQuant) -> Self {
        match value {
            CliKvQuant::F16 => Self::F16,
            CliKvQuant::Q8_0 => Self::Q8_0,
            CliKvQuant::Q4_0 => Self::Q4_0,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMoeOffload {
    Auto,
    Off,
    #[value(alias = "all_cpu")]
    AllCpu,
    #[value(alias = "first_n_layers", alias = "first_n")]
    FirstN,
}

impl From<CliMoeOffload> for MoeOffloadMode {
    fn from(value: CliMoeOffload) -> Self {
        match value {
            CliMoeOffload::Auto => Self::Auto,
            CliMoeOffload::Off => Self::Off,
            CliMoeOffload::AllCpu => Self::AllCpu,
            CliMoeOffload::FirstN => Self::FirstNLayers,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMoeDirectIo {
    Auto,
    On,
    Off,
}

impl From<CliMoeDirectIo> for MoeDirectIoMode {
    fn from(value: CliMoeDirectIo) -> Self {
        match value {
            CliMoeDirectIo::Auto => Self::Auto,
            CliMoeDirectIo::On => Self::ForceOn,
            CliMoeDirectIo::Off => Self::ForceOff,
        }
    }
}

/// Console logging for every command; `serve` also writes rotated files to `<data dir>/logs`.
/// The returned guard flushes the file writer on drop.
fn init_logging(to_file: bool) -> Option<tracing_appender::non_blocking::WorkerGuard> {
    let filter = || {
        tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| DEFAULT_LOG_FILTER.into())
    };
    let console = tracing_subscriber::fmt::layer()
        .with_target(false)
        .with_filter(filter());
    let log_dir = enif_core::default_data_dir().join("logs");
    let file = (to_file && std::fs::create_dir_all(&log_dir).is_ok())
        .then(|| {
            tracing_appender::rolling::Builder::new()
                .rotation(tracing_appender::rolling::Rotation::DAILY)
                .filename_prefix("enif")
                .filename_suffix("log")
                .max_log_files(MAX_LOG_FILES)
                .build(&log_dir)
                .map_err(|err| eprintln!("warning: file logging disabled: {err}"))
                .ok()
        })
        .flatten()
        .map(tracing_appender::non_blocking);
    let (file_layer, guard) = match file {
        Some((writer, guard)) => (
            Some(
                tracing_subscriber::fmt::layer()
                    .with_ansi(false)
                    .with_writer(writer)
                    .with_filter(filter()),
            ),
            Some(guard),
        ),
        None => (None, None),
    };
    tracing_subscriber::registry()
        .with(console)
        .with(file_layer)
        .init();
    guard
}

fn main() -> std::process::ExitCode {
    // Started by the scheduler as an ONNX model server (`enif onnx-serve ...`): serve and exit.
    if let Some(code) = enif_onnx::run_child_if_requested() {
        return code;
    }
    cli_main();
    std::process::ExitCode::SUCCESS
}

/// Fit column of models that run on the CPU (the built-in ONNX engine).
const CPU_FIT_LABEL: &str = "CPU";

#[tokio::main]
async fn cli_main() {
    let cli = Cli::parse();
    let _log_guard = init_logging(matches!(cli.command, Commands::Serve { .. }));
    let config = AppConfig::load_or_default();
    let server_base = cli
        .server_url
        .unwrap_or_else(|| config.server.base_url())
        .trim_end_matches('/')
        .to_string();

    // Commands against a server on this machine can use its local admin token.
    let api_key = cli.api_key.or_else(|| local_admin_token(&server_base));
    if let Err(err) = run(cli.command, config, &server_base, api_key).await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

/// HTTP client for `/enif/*` control routes, authenticating with `--api-key` when given.
/// The local admin token of a server running on this machine (same data directory).
fn local_admin_token(server_base: &str) -> Option<String> {
    let url = reqwest::Url::parse(server_base).ok()?;
    let host = url.host_str()?.trim_matches(['[', ']']);
    let local = host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    if !local {
        return None;
    }
    std::fs::read_to_string(enif_core::default_data_dir().join(enif_server::auth::LOCAL_TOKEN_FILE))
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

fn control_client(api_key: Option<&str>) -> Result<reqwest::Client, Box<dyn std::error::Error>> {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        let mut value = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))?;
        value.set_sensitive(true);
        headers.insert(reqwest::header::AUTHORIZATION, value);
    }
    Ok(reqwest::Client::builder()
        .default_headers(headers)
        .build()?)
}

fn unauthorized_hint(status: reqwest::StatusCode) -> &'static str {
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        " (this server has accounts: pass --api-key or set ENIF_API_KEY; create one with `enif apikey create <name> --scope operator`)"
    } else {
        ""
    }
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = term.recv() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

async fn run(
    command: Commands,
    mut config: AppConfig,
    server_base: &str,
    api_key: Option<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    match command {
        Commands::Serve {
            host,
            port,
            cors,
            api_key: inference_key,
            jit,
            idle_ttl,
            model,
        } => {
            let file_server = config.server.clone();
            if let Some(h) = host {
                config.server.host = h;
            }
            if let Some(p) = port {
                config.server.port = p;
            }
            if let Some(c) = cors {
                config.server.cors_enabled = c;
            }
            if let Some(k) = inference_key {
                config.server.api_key = Some(k);
            }
            if let Some(j) = jit {
                config.server.jit_load = j;
            }
            if let Some(t) = idle_ttl {
                config.server.idle_ttl_secs = t;
            }

            let auth = Arc::new(AuthService::open_default());
            if auth.is_locked() {
                return Err(format!(
                    "the account store {} cannot be read; fix or move it away, then start again",
                    auth.path().display()
                )
                .into());
            }
            let controller = Controller::new(
                config.clone(),
                Arc::clone(&auth),
                ControllerOptions::default(),
            );
            controller.set_command_line_overrides(config.server.clone(), file_server);
            controller.spawn_background_tasks();
            let snapshot = controller.snapshot().await;
            let hw = &snapshot.hardware;

            println!("Enif Local Model Server {}", env!("CARGO_PKG_VERSION"));
            println!(
                "  Hardware : {} | VRAM {} | RAM {}",
                hw.primary_gpu()
                    .map(|g| g.name.as_str())
                    .unwrap_or("CPU Only"),
                format_bytes(hw.total_vram_bytes()),
                format_bytes(hw.ram_total_bytes)
            );
            println!(
                "  Runtime  : {}",
                snapshot
                    .runtime
                    .as_ref()
                    .map(|r| format!("{} ({:?})", r.path.display(), r.backend))
                    .unwrap_or_else(|| {
                        "NOT INSTALLED (run `enif runtime install` or install it from the web UI)"
                            .to_string()
                    })
            );
            println!(
                "  Library  : {} local model(s) in {}",
                snapshot.models.len(),
                config.models_dir.display()
            );

            let mut log_rx = controller.state().log_tx.subscribe();
            let endpoint = controller.start_gateway(None).await?;
            let base = endpoint.trim_end_matches("/v1");
            println!("  API      : {endpoint}");
            if config.web.enabled {
                println!("  Web UI   : {base}/");
            }
            if let Some(token) = auth.setup_token() {
                println!();
                println!("First-run setup: no accounts exist yet.");
                println!(
                    "  On this machine, open http://127.0.0.1:{}/ to create the admin account.",
                    config.server.port
                );
                println!("  From another machine, enter this one-time setup token: {token}");
                println!("  Or run: enif user add <name> --role admin");
                tracing::warn!("First-run setup token: {token}");
            }

            if let Some(m_query) = model {
                // Same matching as `/v1`: the exact id, or a part that matches exactly one model.
                println!("Pre-loading model '{m_query}'...");
                match controller.load_model(&m_query, None).await {
                    Ok(slot) => println!("Loaded '{}'.", slot.model_id),
                    Err(err) => eprintln!("warning: startup model '{m_query}' not loaded: {err}"),
                }
            }

            tokio::spawn(async move {
                while let Ok(entry) = log_rx.recv().await {
                    let tps = entry
                        .tokens_per_sec
                        .map(|t| format!("{t:.1} tok/s"))
                        .unwrap_or_else(|| "-".into());
                    let ttft = entry
                        .ttft_ms
                        .map(|ms| format!("TTFT {ms}ms"))
                        .unwrap_or_default();
                    let queued = entry
                        .queue_ms
                        .filter(|ms| *ms > 0)
                        .map(|ms| format!("queued {ms}ms"))
                        .unwrap_or_default();
                    tracing::info!(
                        "{} {} -> {} | {} | {}ms {} {} {}",
                        entry.method,
                        entry.path,
                        entry.status,
                        entry.model,
                        entry.duration_ms,
                        queued,
                        ttft,
                        tps
                    );
                }
            });

            println!("Press Ctrl+C to stop the server and release VRAM.");
            wait_for_shutdown_signal().await;
            println!(
                "
Shutting down Enif server..."
            );
            controller.shutdown().await;
            Ok(())
        }

        Commands::Tune {
            model,
            status,
            stop,
            apply,
        } => {
            let http = control_client(api_key.as_deref())?;
            tune::run(
                &http,
                server_base,
                tune::TuneArgs {
                    model,
                    status,
                    stop,
                    apply,
                },
            )
            .await
        }

        Commands::Quantize(args) => {
            let http = control_client(api_key.as_deref())?;
            convert::run_quantize(&http, server_base, args).await
        }

        Commands::Convert { action } => {
            let http = control_client(api_key.as_deref())?;
            convert::run_convert(&http, server_base, action).await
        }

        Commands::Health => {
            let resp = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(HEALTH_TIMEOUT_SECS))
                .build()?
                .get(format!("{server_base}/health"))
                .send()
                .await?;
            if !resp.status().is_success() {
                return Err(format!("health check returned {}", resp.status()).into());
            }
            println!("ok");
            Ok(())
        }
        Commands::User { action } => accounts::run_user(action),
        Commands::Apikey { action } => accounts::run_key(action),
        Commands::Service { action } => service::run(action),

        Commands::Ls { dir } => {
            let mut dirs = config.all_model_dirs();
            if let Some(extra) = dir {
                dirs.push(extra);
            }
            let hw = detect_hardware();
            let models = scan_model_directories(&dirs);
            if models.is_empty() {
                println!(
                    "No local .gguf models found in: {}",
                    dirs.iter()
                        .map(|d| d.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                println!(
                    "Use `enif pull <org/repo>` or drop .gguf files into the models directory."
                );
                return Ok(());
            }

            println!(
                "{:<44} {:<10} {:<8} {:<10} {:<15}",
                "MODEL ID", "QUANT", "PARAMS", "SIZE", "VRAM FIT"
            );
            println!("{}", "-".repeat(92));
            for m in models {
                let preset = config.preset_for(&m.id);
                let est =
                    estimate_model_vram(&m, &preset, hw.total_vram_bytes(), hw.ram_total_bytes);
                let params = m
                    .parameter_count()
                    .map(format_params)
                    .unwrap_or_else(|| "-".into());
                println!(
                    "{:<44} {:<10} {:<8} {:<10} {:<15}",
                    truncate_col(&m.id, 43),
                    m.quant_display(),
                    params,
                    format_bytes(m.total_bytes),
                    if m.is_cpu_only() {
                        CPU_FIT_LABEL
                    } else {
                        est.fit.label()
                    }
                );
            }
            Ok(())
        }

        Commands::Ps => {
            let http = control_client(api_key.as_deref())?;
            let resp = http
                .get(format!("{server_base}/enif/status"))
                .send()
                .await?;
            if !resp.status().is_success() {
                return Err(format!(
                    "Server returned {}{}",
                    resp.status(),
                    unauthorized_hint(resp.status())
                )
                .into());
            }
            let status: EnifStatusResponse = resp.json().await?;
            println!(
                "Enif Server http://{}:{}/v1 ({} slot(s) loaded)",
                status.host,
                status.port,
                status.slots.len()
            );
            if status.slots.is_empty() {
                println!("No models currently loaded.");
                return Ok(());
            }
            println!(
                "{:<40} {:<8} {:<10} {:<8} {:<26}",
                "MODEL ID", "BACKEND", "VRAM EST", "REQS", "PRESET"
            );
            println!("{}", "-".repeat(96));
            for slot in status.slots {
                let mut summary = slot.preset.summary();
                if let Some(moe) = slot.moe_plan.as_ref().and_then(|p| p.short_summary()) {
                    summary = format!("{summary} · {moe}");
                }
                println!(
                    "{:<40} {:<8} {:<10} {:<8} {:<26}",
                    truncate_col(&slot.model_id, 39),
                    slot.backend.short_name(),
                    format_bytes(slot.estimated_vram_bytes),
                    slot.requests_served,
                    summary
                );
            }
            Ok(())
        }

        Commands::Load {
            model,
            gpu_layers,
            ctx,
            kv_quant,
            no_flash_attention,
            moe_offload,
            moe_cpu_layers,
            moe_cache_mib,
            moe_cache_cpu_share,
            moe_direct_io,
            moe_pin_mib,
            moe_pin_warmup,
            moe_expert_stats,
        } => {
            // Only the flags given are sent; the server applies them to the model's saved preset.
            let mut overrides = serde_json::Map::new();
            let mut set = |key: &str, value: serde_json::Value| {
                overrides.insert(key.to_string(), value);
            };
            if let Some(ngl) = gpu_layers {
                set("gpu_layers", serde_json::json!(ngl));
            }
            if let Some(c) = ctx {
                set("context_length", serde_json::json!(c));
            }
            if let Some(kv) = kv_quant {
                let q = serde_json::to_value(KvCacheQuant::from(kv))?;
                set("kv_cache_k", q.clone());
                set("kv_cache_v", q);
            }
            if no_flash_attention {
                set("flash_attention", serde_json::json!(false));
            }
            if let Some(offload) = moe_offload {
                set(
                    "moe_offload",
                    serde_json::to_value(MoeOffloadMode::from(offload))?,
                );
            }
            if let Some(n) = moe_cpu_layers {
                set("moe_cpu_layers", serde_json::json!(n));
            }
            if let Some(mib) = moe_cache_mib {
                set("moe_cache_mib", serde_json::json!(mib));
            }
            if let Some(share) = moe_cache_cpu_share {
                set(
                    "moe_cache_cpu_share",
                    serde_json::json!(share.clamp(0.0, 1.0)),
                );
            }
            if let Some(dio) = moe_direct_io {
                set(
                    "moe_direct_io",
                    serde_json::to_value(MoeDirectIoMode::from(dio))?,
                );
            }
            if let Some(mib) = moe_pin_mib {
                set("moe_pin_mib", serde_json::json!(mib));
            }
            if let Some(warmup) = moe_pin_warmup {
                set("moe_pin_warmup", serde_json::json!(warmup));
            }
            if moe_expert_stats {
                set("moe_expert_stats", serde_json::json!(true));
            }

            let http = control_client(api_key.as_deref())?;
            let resp = http
                .post(format!("{server_base}/enif/models/load"))
                .json(&serde_json::json!({
                    "model_id": model,
                    "overrides": overrides
                }))
                .send()
                .await?;
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                return Err(format!("Load failed: {body}{}", unauthorized_hint(status)).into());
            }
            let slot: enif_runtime::LoadedSlotInfo = resp.json().await?;
            println!(
                "Loaded '{}' on port {} ({:?}, {})",
                slot.model_id,
                slot.port,
                slot.backend,
                slot.preset.summary()
            );
            Ok(())
        }

        Commands::Unload { model, all } => {
            if !all && model.is_none() {
                return Err("Specify a model ID or pass --all".into());
            }
            let http = control_client(api_key.as_deref())?;
            let resp = http
                .post(format!("{server_base}/enif/models/unload"))
                .json(&serde_json::json!({
                    "model_id": model,
                    "all": all
                }))
                .send()
                .await?;
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                return Err(format!("Unload failed: {body}{}", unauthorized_hint(status)).into());
            }
            println!("Unloaded successfully.");
            Ok(())
        }

        Commands::Search { query, limit } => {
            let client = HfClient::new(config.hf_token.clone());
            let repos = client.search_gguf_models(&query, limit).await?;
            println!("{:<52} {:<12} {:<8}", "REPOSITORY", "DOWNLOADS", "LIKES");
            println!("{}", "-".repeat(74));
            for r in repos {
                println!(
                    "{:<52} {:<12} {:<8}",
                    truncate_col(&r.id, 51),
                    r.downloads,
                    r.likes
                );
            }
            Ok(())
        }

        Commands::Pull { repo, quant } => {
            let client = HfClient::new(config.hf_token.clone());
            let hw = detect_hardware();
            println!("Inspecting model files in '{repo}'...");
            let options = client.list_gguf_files(&repo).await?;
            let candidates: Vec<_> = options
                .into_iter()
                .filter(|o| !o.is_mmproj && !o.is_auxiliary)
                .collect();
            if candidates.is_empty() {
                return Err(format!(
                    "No .gguf files or ONNX speech models found in repository '{repo}'"
                )
                .into());
            }

            let chosen = if let Some(q) = quant {
                let q_up = q.to_ascii_uppercase();
                candidates
                    .iter()
                    .find(|o| {
                        o.quant
                            .as_deref()
                            .is_some_and(|oq| oq.eq_ignore_ascii_case(&q_up))
                            || o.display_name.to_ascii_uppercase().contains(&q_up)
                    })
                    .cloned()
                    .ok_or_else(|| format!("Quantization '{q}' not found in '{repo}'"))?
            } else {
                // Default preference order: Q4_K_M -> Q5_K_M -> Q6_K -> Q8_0 -> first available.
                ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
                    .iter()
                    .find_map(|pref| {
                        candidates
                            .iter()
                            .find(|o| o.quant.as_deref() == Some(*pref))
                            .cloned()
                    })
                    .unwrap_or_else(|| candidates[0].clone())
            };

            let fit = chosen.estimate_fit(
                &config.default_preset,
                hw.total_vram_bytes(),
                hw.ram_total_bytes,
            );
            println!(
                "Selected: {} ({}) | Est VRAM {} | Fit: {}",
                chosen.display_name,
                format_bytes(chosen.total_bytes),
                format_bytes(fit.total_required_bytes),
                if chosen.is_onnx() {
                    CPU_FIT_LABEL
                } else {
                    fit.fit.label()
                }
            );

            let files = download_option_blocking(
                &client,
                &chosen,
                &config.models_dir,
                |done, total, speed| {
                    let pct = if total > 0 {
                        (done as f64 / total as f64) * 100.0
                    } else {
                        0.0
                    };
                    print!(
                        "\r  {pct:5.1}%  {} / {}  ({}/s)   ",
                        format_bytes(done),
                        format_bytes(total),
                        format_bytes(speed)
                    );
                    let _ = std::io::stdout().flush();
                },
            )
            .await?;
            println!(
                "\nSaved {} file(s) to {}",
                files.len(),
                config.models_dir.display()
            );
            // A server that is already running lists the new model right away.
            let rescanned = match control_client(api_key.as_deref()) {
                Ok(http) => http
                    .post(format!("{server_base}/api/models/rescan"))
                    .timeout(RESCAN_TIMEOUT)
                    .send()
                    .await
                    .is_ok_and(|r| r.status().is_success()),
                Err(_) => false,
            };
            if rescanned {
                println!("The running Enif server at {server_base} now lists it.");
            }
            Ok(())
        }

        Commands::Hw => {
            let hw = detect_hardware();
            println!("OS / Arch : {} / {}", hw.os, hw.arch);
            println!(
                "CPU       : {} ({} physical / {} logical cores)",
                hw.cpu_brand, hw.cpu_physical_cores, hw.cpu_logical_cores
            );
            println!(
                "System RAM: {} used / {} total ({} available)",
                format_bytes(hw.ram_used_bytes),
                format_bytes(hw.ram_total_bytes),
                format_bytes(hw.ram_available_bytes)
            );
            println!("Backend   : {}", hw.recommended_backend.label());
            if hw.gpus.is_empty() {
                println!("GPUs      : None detected (CPU fallback)");
            } else {
                println!("GPUs:");
                for g in &hw.gpus {
                    println!(
                        "  [{}] {} ({}) | VRAM: {} used / {} total | {}",
                        g.index,
                        g.name,
                        g.vendor.label(),
                        format_bytes(g.vram_used_bytes),
                        format_bytes(g.vram_total_bytes),
                        if g.is_integrated {
                            "Integrated"
                        } else {
                            "Discrete"
                        }
                    );
                }
            }
            Ok(())
        }

        Commands::Runtime { action } => {
            let hw = detect_hardware();
            match action {
                RuntimeAction::Status => {
                    let runtimes = discover_all_runtimes(&config, &hw);
                    for engine in ModelEngine::ALL {
                        match runtimes.get(&engine) {
                            Some(bin) => {
                                println!("{} ({}):", engine.label(), engine.binary_name());
                                println!("  Path    : {}", bin.path.display());
                                if let Some(lib) = &bin.library_path {
                                    println!("  Library : {}", lib.display());
                                }
                                let backend_lbl = if engine == ModelEngine::Onnx
                                    && bin.backend == BackendPreference::Metal
                                {
                                    "Apple CoreML"
                                } else {
                                    bin.backend.label()
                                };
                                println!("  Backend : {backend_lbl}");
                                println!("  Source  : {:?}", bin.source);
                                if let Some(v) = &bin.version {
                                    println!("  Release : {v}");
                                }
                            }
                            None => {
                                println!(
                                    "{} ({}): not installed (run `enif runtime install --engine {}`)",
                                    engine.label(),
                                    engine.binary_name(),
                                    engine.short_name()
                                );
                            }
                        }
                    }
                    Ok(())
                }
                RuntimeAction::Rollback { engine, backend } => {
                    let engine: ModelEngine = engine.into();
                    let pref = hw.resolve_backend(configured_backend(backend, &config));
                    let tag = rollback_engine_runtime(engine, &config.runtime_dir, pref)?;
                    println!(
                        "Active {} ({}) runtime is now {tag}. Models loaded from now on use it; loaded models keep their build until they reload.",
                        engine.label(),
                        pref.label()
                    );
                    Ok(())
                }
                RuntimeAction::Install {
                    engine,
                    backend,
                    channel,
                    build,
                } => {
                    let engine: ModelEngine = engine.into();
                    let pref = hw.resolve_backend(configured_backend(backend, &config));
                    let chosen_channel = channel.map(RuntimeChannel::from);
                    let active_channel = chosen_channel.unwrap_or(config.runtime_channel);
                    let pin = build.clone();
                    println!(
                        "Installing {} runtime ({}) into {}...",
                        engine.label(),
                        pref.label(),
                        config.runtime_dir.display()
                    );
                    let build = if engine == ModelEngine::LlamaCpp {
                        build.or_else(|| {
                            (chosen_channel.is_none()
                                || chosen_channel == Some(config.runtime_channel))
                            .then(|| config.runtime_build.clone())
                            .flatten()
                        })
                    } else {
                        build
                    };
                    let bin = install_engine_runtime(
                        engine,
                        pref,
                        &config.runtime_dir,
                        active_channel,
                        build.as_deref(),
                        |done, total, msg| {
                            if total > 0 {
                                let pct = (done as f64 / total as f64) * 100.0;
                                print!(
                                    "\r  {msg} {pct:5.1}% ({} / {})   ",
                                    format_bytes(done),
                                    format_bytes(total)
                                );
                            } else {
                                print!("\r  {msg}   ");
                            }
                            let _ = std::io::stdout().flush();
                        },
                    )
                    .await?;
                    let installed_target =
                        bin.library_path.as_deref().unwrap_or(bin.path.as_path());
                    println!(
                        "\nInstalled {} ({})",
                        installed_target.display(),
                        bin.version.as_deref().unwrap_or("latest")
                    );
                    let mut dirty = false;
                    if engine == ModelEngine::LlamaCpp {
                        if let Some(ch) = chosen_channel.filter(|&c| c != config.runtime_channel) {
                            config.runtime_channel = ch;
                            if pin.is_none() {
                                config.runtime_build = None;
                            }
                            dirty = true;
                            println!(
                                "Saved runtime channel '{}'; future updates use {}.",
                                ch.label(),
                                ch.github_repo()
                            );
                        }
                        // `--build` pins the build, like the build field in the web UI.
                        if let Some(pin) = pin.filter(|b| config.runtime_build.as_ref() != Some(b))
                        {
                            config.runtime_build = Some(pin.clone());
                            dirty = true;
                            println!(
                                "Pinned build {pin}; updates install it until you change the pin (restart a running server to pick it up)."
                            );
                        }
                    }
                    if dirty {
                        config.save()?;
                    }
                    Ok(())
                }
            }
        }
    }
}

/// `--backend auto` follows the backend chosen in the configuration, like the server does.
fn configured_backend(cli: CliBackend, config: &AppConfig) -> BackendPreference {
    match BackendPreference::from(cli) {
        BackendPreference::Auto => config.backend_preference,
        explicit => explicit,
    }
}

fn truncate_col(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
