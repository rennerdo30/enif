mod accounts;
mod convert;
mod service;
mod tune;

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand, ValueEnum};
use enif_core::{
    AppConfig, BackendPreference, KvCacheQuant, ModelEngine, MoeDirectIoMode, MoeOffloadMode, Role,
    RuntimeChannel, estimate_model_vram, format_bytes, format_params, scan_model_directories,
};
use enif_hf::{
    HfClient, HfSearchDirection, HfSearchFormat, HfSearchSort, download_option_blocking,
};
use enif_hw::detect_hardware;
use enif_runtime::{
    discover_all_runtimes, discover_runtime, install_engine_runtime, rollback_engine_runtime,
};
use enif_server::auth::AuthService;
use enif_server::auth::store::KeyScope;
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
    /// Run a llama.cpp RPC worker for combining GPU VRAM across pods or machines.
    RpcWorker {
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 50052)]
        port: u16,
        /// Memory limit in MiB passed to `rpc-server -m` (optional).
        #[arg(long)]
        mem_mib: Option<u64>,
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
    /// Search Hugging Face Hub for model repositories.
    Search {
        query: String,
        #[arg(long, default_value_t = 12)]
        limit: usize,
        /// Model format filter (`gguf` or `safetensors`).
        #[arg(long, value_enum, default_value_t = CliSearchFormat::Gguf)]
        format: CliSearchFormat,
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
    /// Run Enif as a background service (systemd on Linux, launchd on macOS, Task Scheduler on Windows).
    Service {
        #[command(subcommand)]
        action: service::ServiceAction,
    },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
enum CliSearchFormat {
    #[default]
    Gguf,
    Safetensors,
    Mlx,
}

impl From<CliSearchFormat> for HfSearchFormat {
    fn from(value: CliSearchFormat) -> Self {
        match value {
            CliSearchFormat::Gguf => Self::Gguf,
            CliSearchFormat::Safetensors => Self::Safetensors,
            CliSearchFormat::Mlx => Self::Mlx,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliEngine {
    Llama,
    Whisper,
    Sd,
    Onnx,
    Mlx,
}

impl From<CliEngine> for ModelEngine {
    fn from(value: CliEngine) -> Self {
        match value {
            CliEngine::Llama => Self::LlamaCpp,
            CliEngine::Whisper => Self::WhisperCpp,
            CliEngine::Sd => Self::StableDiffusionCpp,
            CliEngine::Onnx => Self::Onnx,
            CliEngine::Mlx => Self::Mlx,
        }
    }
}

#[derive(Debug, Subcommand)]
enum RuntimeAction {
    /// Inspect discovered runtime binaries (llama.cpp, whisper.cpp, stable-diffusion.cpp, ONNX Runtime, MLX).
    Status,
    /// Download and install a prebuilt runtime engine for this OS & GPU.
    Install {
        /// Inference engine to install (`llama`, `whisper`, `sd`, `onnx`, or `mlx`).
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
        /// Inference engine to roll back (`llama`, `whisper`, `sd`, `onnx`, or `mlx`).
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
            let port_env = non_empty_env("PORT");
            let env_host = non_empty_env("ENIF_HOST");
            let runpod_pod_id = non_empty_env("RUNPOD_POD_ID");

            config.server.host = resolve_serve_host(
                host.as_deref(),
                env_host.as_deref(),
                runpod_pod_id.as_deref(),
                port_env.as_deref(),
                &config.server.host,
            );
            if let Some(p) = port {
                config.server.port = p;
            } else if let Some(raw) = &port_env {
                match raw.parse::<u16>().ok().filter(|p| *p > 0) {
                    Some(p) => config.server.port = p,
                    None => tracing::warn!("Ignoring invalid PORT env var value '{raw}'"),
                }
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

            if let Some(v) = non_empty_env("ENIF_CLUSTER_ENABLED").and_then(|s| parse_bool_env(&s))
            {
                config.cluster.enabled = v;
            }
            if let Some(v) =
                non_empty_env("ENIF_CLUSTER_SERVE_LOCALLY").and_then(|s| parse_bool_env(&s))
            {
                config.cluster.serve_locally = v;
            }
            if let Some(v) =
                non_empty_env("ENIF_CLUSTER_ALLOW_REGISTER").and_then(|s| parse_bool_env(&s))
            {
                config.cluster.allow_worker_registration = v;
            }

            let cluster_api_key = non_empty_env("ENIF_CLUSTER_API_KEY");
            let bootstrap_api_key = non_empty_env("ENIF_BOOTSTRAP_API_KEY");

            if let Some(peers_raw) = non_empty_env("ENIF_CLUSTER_PEERS") {
                let peers = parse_cluster_peers(&peers_raw);
                merge_cluster_peers(
                    &mut config.cluster.nodes,
                    &peers,
                    cluster_api_key.as_deref(),
                );
            }
            if let Some(rpc_raw) = non_empty_env("ENIF_RPC_SERVERS") {
                let rpc: Vec<String> = rpc_raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| {
                        !s.is_empty()
                            && !s.starts_with('-')
                            && !s.chars().any(|c| c.is_whitespace() || c.is_control())
                    })
                    .map(ToString::to_string)
                    .collect();
                if !rpc.is_empty() {
                    config.default_preset.rpc_servers = rpc;
                }
            }

            let instant = resolve_instant_cluster(
                non_empty_env("ENIF_INSTANT_CLUSTER_MODE").as_deref(),
                non_empty_env("NODE_RANK").as_deref(),
                non_empty_env("PRIMARY_ADDR").as_deref(),
                non_empty_env("NODE_ADDR").as_deref(),
                config.server.port,
            );
            let mut rank = 0u32;
            if let Some(ref ic) = instant {
                rank = ic.rank;
                if ic.is_primary {
                    config.cluster.enabled = true;
                    config.cluster.allow_worker_registration = true;
                    tracing::info!(
                        "RunPod Instant Cluster primary detected (rank=0); enabled cluster mode and worker registration"
                    );
                } else {
                    tracing::info!("RunPod Instant Cluster worker detected (rank={})", ic.rank);
                }
            }

            let master_url = non_empty_env("ENIF_CLUSTER_MASTER_URL")
                .map(|u| u.trim_end_matches('/').to_string())
                .or_else(|| instant.as_ref().and_then(|ic| ic.master_url.clone()));
            let advertise_url = non_empty_env("ENIF_ADVERTISE_URL")
                .map(|u| u.trim_end_matches('/').to_string())
                .or_else(|| instant.as_ref().and_then(|ic| ic.advertise_url.clone()));
            let bootstrap_models = non_empty_env("ENIF_BOOTSTRAP_MODELS")
                .map(|s| parse_bootstrap_models(&s))
                .unwrap_or_default();
            let preload_model = model.or_else(|| non_empty_env("ENIF_PRELOAD_MODEL"));

            let auth = Arc::new(AuthService::open_default());
            if auth.is_locked() {
                return Err(format!(
                    "the account store {} cannot be read; fix or move it away, then start again",
                    auth.path().display()
                )
                .into());
            }

            if let (Some(admin_user), Some(admin_pass)) = (
                non_empty_env("ENIF_BOOTSTRAP_ADMIN_USER"),
                non_empty_env("ENIF_BOOTSTRAP_ADMIN_PASSWORD"),
            ) && !auth.has_users()
            {
                match auth.write(|d| d.create_user(&admin_user, Some(&admin_pass), Role::Admin)) {
                    Ok(user) => {
                        tracing::info!("Bootstrapped admin account '{}'", user.username);
                    }
                    Err(err) => {
                        return Err(format!(
                            "failed to bootstrap admin account '{admin_user}': {err}"
                        )
                        .into());
                    }
                }
            }
            if let Some(ref secret) = bootstrap_api_key {
                match auth.write(|d| Ok(d.ensure_api_key("bootstrap", secret, KeyScope::Operator)))
                {
                    Ok(true) => tracing::info!("Bootstrapped API key 'bootstrap'"),
                    Ok(false) => {}
                    Err(err) => {
                        return Err(format!("failed to bootstrap API key: {err}").into());
                    }
                }
            }
            if let Some(ref secret) = cluster_api_key
                && bootstrap_api_key.as_deref() != Some(secret.as_str())
            {
                match auth.write(|d| Ok(d.ensure_api_key("cluster", secret, KeyScope::Operator))) {
                    Ok(true) => tracing::info!("Bootstrapped API key 'cluster'"),
                    Ok(false) => {}
                    Err(err) => {
                        return Err(format!("failed to bootstrap cluster API key: {err}").into());
                    }
                }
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

            let needs_bootstrap = !bootstrap_models.is_empty() || preload_model.is_some();
            if needs_bootstrap {
                controller.state().set_startup_ready(false);
            }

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

            let bootstrap_task = if needs_bootstrap {
                let ctrl = controller.clone();
                let hf_token = config.hf_token.clone();
                let models_dir = config.models_dir.clone();
                Some(tokio::spawn(async move {
                    if let Err(err) = run_startup_bootstrap(
                        ctrl.clone(),
                        hf_token,
                        models_dir,
                        bootstrap_models,
                        preload_model,
                    )
                    .await
                    {
                        tracing::error!("Startup bootstrap failed: {err}");
                        ctrl.state().set_startup_failed(true);
                    } else {
                        ctrl.state().set_startup_ready(true);
                        tracing::info!("Startup bootstrap complete; /ping is now healthy");
                    }
                }))
            } else {
                None
            };

            let register_task = if let (Some(master), Some(advertise)) = (master_url, advertise_url)
            {
                let raw_name = non_empty_env("ENIF_NODE_NAME")
                    .or(runpod_pod_id)
                    .or_else(|| non_empty_env("HOSTNAME"))
                    .or_else(|| non_empty_env("COMPUTERNAME"))
                    .unwrap_or_else(|| format!("node-{rank}"));
                let node_name = sanitize_node_name(&raw_name, rank);
                let reg_key = cluster_api_key.or(bootstrap_api_key);
                Some(tokio::spawn(async move {
                    self_register_with_backoff(master, node_name, advertise, reg_key).await;
                }))
            } else {
                None
            };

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
            if let Some(task) = bootstrap_task {
                task.abort();
            }
            if let Some(task) = register_task {
                task.abort();
            }
            println!(
                "
Shutting down Enif server..."
            );
            controller.shutdown().await;
            Ok(())
        }

        Commands::RpcWorker {
            host,
            port,
            mem_mib,
        } => {
            let trimmed_host = host.trim();
            if trimmed_host.is_empty()
                || trimmed_host.starts_with('-')
                || trimmed_host
                    .chars()
                    .any(|c| c.is_whitespace() || c.is_control())
            {
                return Err(format!("Invalid --host value '{host}'").into());
            }
            let hw = detect_hardware();
            let bin = discover_rpc_server(&config, &hw).ok_or(
                "Could not find `rpc-server` next to the discovered llama-server binary or on PATH",
            )?;
            tracing::info!(
                "Starting RPC worker: {} -H {trimmed_host} -p {port}",
                bin.display()
            );
            let mut cmd = tokio::process::Command::new(&bin);
            cmd.arg("-H")
                .arg(trimmed_host)
                .arg("-p")
                .arg(port.to_string());
            if let Some(mib) = mem_mib {
                cmd.arg("-m").arg(mib.to_string());
            }
            cmd.stdin(std::process::Stdio::inherit())
                .stdout(std::process::Stdio::inherit())
                .stderr(std::process::Stdio::inherit());
            let mut child = cmd
                .spawn()
                .map_err(|err| format!("failed to start rpc-server at {}: {err}", bin.display()))?;
            tokio::select! {
                status = child.wait() => {
                    let status = status?;
                    if !status.success() {
                        return Err(format!("rpc-server exited with status {status}").into());
                    }
                }
                _ = wait_for_shutdown_signal() => {
                    tracing::info!("Stopping RPC worker...");
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                }
            }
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
                let mut summary = slot.preset.summary(slot.engine);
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
                slot.preset.summary(slot.engine)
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

        Commands::Search {
            query,
            limit,
            format,
        } => {
            let client = HfClient::new(config.hf_token.clone());
            let repos = client
                .search_models_detailed(
                    &query,
                    format.into(),
                    HfSearchSort::Downloads,
                    HfSearchDirection::Desc,
                    limit,
                )
                .await?;
            if matches!(format, CliSearchFormat::Safetensors | CliSearchFormat::Mlx) {
                println!(
                    "{:<52} {:<12} {:<8} {:<10}",
                    "REPOSITORY", "DOWNLOADS", "LIKES", "SIZE"
                );
                println!("{}", "-".repeat(86));
                for r in repos {
                    let size = r
                        .safetensors_total_bytes
                        .map(format_bytes)
                        .unwrap_or_else(|| "-".into());
                    println!(
                        "{:<52} {:<12} {:<8} {:<10}",
                        truncate_col(&r.repo.id, 51),
                        r.repo.downloads,
                        r.repo.likes,
                        size
                    );
                }
            } else {
                println!("{:<52} {:<12} {:<8}", "REPOSITORY", "DOWNLOADS", "LIKES");
                println!("{}", "-".repeat(74));
                for r in repos {
                    println!(
                        "{:<52} {:<12} {:<8}",
                        truncate_col(&r.repo.id, 51),
                        r.repo.downloads,
                        r.repo.likes
                    );
                }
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

            let chosen =
                select_hf_option(&candidates, quant.as_deref()).ok_or_else(|| {
                    match quant.as_deref() {
                        Some(q) => format!("Quantization '{q}' not found in '{repo}'"),
                        None => format!("No usable model option found in '{repo}'"),
                    }
                })?;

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

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn parse_bool_env(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn resolve_serve_host(
    cli_host: Option<&str>,
    env_host: Option<&str>,
    runpod_pod_id: Option<&str>,
    port_env: Option<&str>,
    default_host: &str,
) -> String {
    if let Some(h) = cli_host.map(str::trim).filter(|s| !s.is_empty()) {
        return h.to_string();
    }
    if let Some(h) = env_host.map(str::trim).filter(|s| !s.is_empty()) {
        return h.to_string();
    }
    if runpod_pod_id.is_some_and(|s| !s.trim().is_empty())
        || port_env.is_some_and(|s| !s.trim().is_empty())
    {
        return "0.0.0.0".to_string();
    }
    default_host.to_string()
}

fn parse_cluster_peers(raw: &str) -> Vec<(String, String)> {
    raw.split(',')
        .filter_map(|entry| {
            let (name, url) = entry.trim().split_once('=')?;
            let name = name.trim();
            let url = url.trim().trim_end_matches('/');
            if name.is_empty() || url.is_empty() {
                return None;
            }
            Some((name.to_string(), url.to_string()))
        })
        .collect()
}

fn merge_cluster_peers(
    nodes: &mut Vec<enif_core::ClusterNode>,
    peers: &[(String, String)],
    api_key: Option<&str>,
) {
    let key = api_key.map(str::trim).filter(|k| !k.is_empty());
    for (name, url) in peers {
        if let Some(existing) = nodes.iter_mut().find(|n| n.name.eq_ignore_ascii_case(name)) {
            existing.url = url.clone();
            existing.enabled = true;
            if let Some(k) = key {
                existing.api_key = Some(k.to_string());
            }
        } else {
            nodes.push(enif_core::ClusterNode {
                replicate: Vec::new(),
                name: name.clone(),
                url: url.clone(),
                api_key: key.map(ToOwned::to_owned),
                enabled: true,
            });
        }
    }
}

fn parse_bootstrap_model_spec(raw: &str) -> Option<(String, Option<String>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.split_once(':') {
        Some((repo, quant)) => {
            let repo = repo.trim();
            if repo.is_empty() {
                return None;
            }
            let quant = quant.trim();
            let quant = (!quant.is_empty()).then(|| quant.to_string());
            Some((repo.to_string(), quant))
        }
        None => Some((trimmed.to_string(), None)),
    }
}

fn parse_bootstrap_models(raw: &str) -> Vec<(String, Option<String>)> {
    raw.split(',')
        .filter_map(parse_bootstrap_model_spec)
        .collect()
}

fn format_http_url(addr: &str, port: u16) -> String {
    let trimmed = addr.trim().trim_end_matches('/');
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return trimmed.to_string();
    }
    if trimmed.contains(':') && !trimmed.starts_with('[') {
        format!("http://[{trimmed}]:{port}")
    } else {
        format!("http://{trimmed}:{port}")
    }
}

fn sanitize_node_name(raw: &str, rank: u32) -> String {
    let clean: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .take(48)
        .collect();
    if clean.is_empty() {
        format!("node-{rank}")
    } else {
        clean
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct InstantClusterEnv {
    is_primary: bool,
    rank: u32,
    master_url: Option<String>,
    advertise_url: Option<String>,
}

fn resolve_instant_cluster(
    mode: Option<&str>,
    rank_raw: Option<&str>,
    primary_addr: Option<&str>,
    node_addr: Option<&str>,
    port: u16,
) -> Option<InstantClusterEnv> {
    if !mode.is_some_and(|m| m.trim().eq_ignore_ascii_case("cluster")) {
        return None;
    }
    let primary = primary_addr.map(str::trim).filter(|s| !s.is_empty())?;
    let rank: u32 = rank_raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|r| r.parse().ok())
        .unwrap_or(0);
    let advertise_url = node_addr
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|a| format_http_url(a, port));
    if rank == 0 {
        Some(InstantClusterEnv {
            is_primary: true,
            rank,
            master_url: None,
            advertise_url,
        })
    } else {
        Some(InstantClusterEnv {
            is_primary: false,
            rank,
            master_url: Some(format_http_url(primary, port)),
            advertise_url,
        })
    }
}

fn select_hf_option(
    candidates: &[enif_hf::HfGgufOption],
    quant: Option<&str>,
) -> Option<enif_hf::HfGgufOption> {
    if candidates.is_empty() {
        return None;
    }
    if let Some(q) = quant {
        let q_up = q.to_ascii_uppercase();
        return candidates
            .iter()
            .find(|o| {
                o.quant
                    .as_deref()
                    .is_some_and(|oq| oq.eq_ignore_ascii_case(&q_up))
                    || o.display_name.to_ascii_uppercase().contains(&q_up)
            })
            .cloned();
    }
    // Default preference order: Q4_K_M -> Q5_K_M -> Q6_K -> Q8_0 -> first available.
    ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
        .iter()
        .find_map(|pref| {
            candidates
                .iter()
                .find(|o| o.quant.as_deref() == Some(*pref))
                .cloned()
        })
        .or_else(|| candidates.first().cloned())
}

fn discover_rpc_server(config: &AppConfig, hw: &enif_hw::HardwareSnapshot) -> Option<PathBuf> {
    let bin_name = if cfg!(windows) {
        "rpc-server.exe"
    } else {
        "rpc-server"
    };
    if let Some(llama) = discover_runtime(config, hw) {
        let mut dir_opt = llama.path.parent();
        for _ in 0..3 {
            let Some(dir) = dir_opt else { break };
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return Some(candidate);
            }
            dir_opt = dir.parent();
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

async fn run_startup_bootstrap(
    controller: Controller,
    hf_token: Option<String>,
    models_dir: PathBuf,
    bootstrap_models: Vec<(String, Option<String>)>,
    preload_model: Option<String>,
) -> Result<(), String> {
    if !bootstrap_models.is_empty() {
        let client = HfClient::new(hf_token);
        for (repo, quant) in bootstrap_models {
            let already_present = {
                let models = controller.state().models.read().await;
                models.iter().any(|m| {
                    let repo_match = m
                        .source_repo
                        .as_deref()
                        .is_some_and(|r| r.eq_ignore_ascii_case(&repo));
                    if !repo_match {
                        return false;
                    }
                    match quant.as_deref() {
                        Some(q) => {
                            let q_up = q.to_ascii_uppercase();
                            m.quant
                                .as_deref()
                                .is_some_and(|mq| mq.eq_ignore_ascii_case(&q_up))
                                || m.id.to_ascii_uppercase().contains(&q_up)
                        }
                        None => true,
                    }
                })
            };
            if already_present {
                tracing::info!("Bootstrap model '{repo}' already present locally; skipping");
                continue;
            }
            tracing::info!("Downloading bootstrap model '{repo}' ({quant:?})...");
            let options = client
                .list_gguf_files(&repo)
                .await
                .map_err(|e| format!("failed to inspect '{repo}': {e}"))?;
            let candidates: Vec<_> = options
                .into_iter()
                .filter(|o| !o.is_mmproj && !o.is_auxiliary)
                .collect();
            let chosen =
                select_hf_option(&candidates, quant.as_deref()).ok_or_else(|| {
                    match quant.as_deref() {
                        Some(q) => format!("quantization '{q}' not found in '{repo}'"),
                        None => format!("no .gguf or ONNX speech models found in '{repo}'"),
                    }
                })?;
            download_option_blocking(&client, &chosen, &models_dir, |_done, _total, _speed| {})
                .await
                .map_err(|e| format!("failed to download '{repo}': {e}"))?;
            controller.rescan_models().await;
            tracing::info!(
                "Downloaded bootstrap model '{repo}' ({})",
                chosen.display_name
            );
        }
    }

    if let Some(m_query) = preload_model {
        tracing::info!("Pre-loading model '{m_query}'...");
        let slot = controller
            .load_model(&m_query, None)
            .await
            .map_err(|err| format!("startup model '{m_query}' failed to load: {err}"))?;
        tracing::info!("Pre-loaded '{}'", slot.model_id);
    }

    Ok(())
}

async fn self_register_with_backoff(
    master_url: String,
    node_name: String,
    advertise_url: String,
    api_key: Option<String>,
) {
    let endpoint = format!("{}/api/cluster/register", master_url.trim_end_matches('/'));
    let client = match control_client(api_key.as_deref()) {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!("Cannot create HTTP client for cluster registration: {err}");
            return;
        }
    };
    let mut payload = serde_json::json!({
        "name": node_name,
        "url": advertise_url,
    });
    if let Some(key) = api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
        payload["api_key"] = serde_json::Value::String(key.to_string());
    }
    let mut delay = std::time::Duration::from_secs(1);
    let max_delay = std::time::Duration::from_secs(30);
    loop {
        match client
            .post(&endpoint)
            .timeout(std::time::Duration::from_secs(10))
            .json(&payload)
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                tracing::info!(
                    "Registered worker '{node_name}' ({advertise_url}) with master {master_url}"
                );
                return;
            }
            Ok(resp) => {
                tracing::warn!(
                    "Worker registration at {endpoint} returned {}; retrying in {}s",
                    resp.status(),
                    delay.as_secs()
                );
            }
            Err(err) => {
                tracing::warn!(
                    "Worker registration at {endpoint} failed ({err}); retrying in {}s",
                    delay.as_secs()
                );
            }
        }
        tokio::time::sleep(delay).await;
        delay = (delay * 2).min(max_delay);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bool_env_values() {
        for v in ["1", "true", "TRUE", "yes", " Yes ", "on"] {
            assert_eq!(parse_bool_env(v), Some(true), "{v}");
        }
        for v in ["0", "false", "FALSE", "no", " No ", "off"] {
            assert_eq!(parse_bool_env(v), Some(false), "{v}");
        }
        for v in ["", "maybe", "2"] {
            assert_eq!(parse_bool_env(v), None, "{v}");
        }
    }

    #[test]
    fn parses_cluster_peers_and_merges_preserving_replicate() {
        let peers = parse_cluster_peers(
            " gpu-2 = http://10.0.0.2:1234/ , invalid, =http://x, gpu-3=https://gpu3:8080 ",
        );
        assert_eq!(
            peers,
            vec![
                ("gpu-2".into(), "http://10.0.0.2:1234".into()),
                ("gpu-3".into(), "https://gpu3:8080".into()),
            ]
        );
        let mut nodes = vec![enif_core::ClusterNode {
            replicate: vec!["model-a".into()],
            name: "gpu-2".into(),
            url: "http://old:1234".into(),
            api_key: Some("old-key".into()),
            enabled: false,
        }];
        merge_cluster_peers(&mut nodes, &peers, Some("shared-key"));
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].url, "http://10.0.0.2:1234");
        assert_eq!(nodes[0].replicate, vec!["model-a"]);
        assert_eq!(nodes[0].api_key.as_deref(), Some("shared-key"));
        assert!(nodes[0].enabled);
        assert_eq!(nodes[1].name, "gpu-3");
        assert_eq!(nodes[1].api_key.as_deref(), Some("shared-key"));
    }

    #[test]
    fn parses_bootstrap_model_specs() {
        assert_eq!(
            parse_bootstrap_model_spec("bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"),
            Some((
                "bartowski/Llama-3.2-3B-Instruct-GGUF".into(),
                Some("Q4_K_M".into())
            ))
        );
        assert_eq!(
            parse_bootstrap_model_spec(" org/repo "),
            Some(("org/repo".into(), None))
        );
        assert_eq!(
            parse_bootstrap_model_spec("org/repo : "),
            Some(("org/repo".into(), None))
        );
        assert_eq!(parse_bootstrap_model_spec("   "), None);
        assert_eq!(parse_bootstrap_model_spec(":Q4_K_M"), None);
        assert_eq!(
            parse_bootstrap_models("org/a:Q4_K_M, , org/b"),
            vec![
                ("org/a".into(), Some("Q4_K_M".into())),
                ("org/b".into(), None)
            ]
        );
    }

    #[test]
    fn resolves_instant_cluster_env_and_serve_host() {
        assert_eq!(
            resolve_instant_cluster(None, Some("0"), Some("10.0.0.1"), Some("10.0.0.1"), 8080),
            None
        );
        assert_eq!(
            resolve_instant_cluster(Some("cluster"), Some("0"), None, Some("10.0.0.1"), 8080),
            None
        );
        let primary = resolve_instant_cluster(
            Some("CLUSTER"),
            None,
            Some("10.0.0.1"),
            Some("10.0.0.1"),
            8080,
        )
        .unwrap();
        assert!(primary.is_primary);
        assert_eq!(primary.rank, 0);
        assert_eq!(primary.master_url, None);

        let worker = resolve_instant_cluster(
            Some("cluster"),
            Some("2"),
            Some("10.0.0.1"),
            Some("10.0.0.3"),
            8080,
        )
        .unwrap();
        assert!(!worker.is_primary);
        assert_eq!(worker.rank, 2);
        assert_eq!(worker.master_url.as_deref(), Some("http://10.0.0.1:8080"));
        assert_eq!(
            worker.advertise_url.as_deref(),
            Some("http://10.0.0.3:8080")
        );

        let ipv6_worker = resolve_instant_cluster(
            Some("cluster"),
            Some("1"),
            Some("fd00::1"),
            Some("fd00::2"),
            1234,
        )
        .unwrap();
        assert_eq!(
            ipv6_worker.master_url.as_deref(),
            Some("http://[fd00::1]:1234")
        );
        assert_eq!(
            ipv6_worker.advertise_url.as_deref(),
            Some("http://[fd00::2]:1234")
        );

        assert_eq!(
            resolve_serve_host(
                Some("127.0.0.1"),
                Some("0.0.0.0"),
                Some("pod"),
                Some("8000"),
                "::"
            ),
            "127.0.0.1"
        );
        assert_eq!(
            resolve_serve_host(
                None,
                Some("10.0.0.5"),
                Some("pod"),
                Some("8000"),
                "127.0.0.1"
            ),
            "10.0.0.5"
        );
        assert_eq!(
            resolve_serve_host(None, None, Some("pod-123"), None, "127.0.0.1"),
            "0.0.0.0"
        );
        assert_eq!(
            resolve_serve_host(None, None, None, Some("8080"), "127.0.0.1"),
            "0.0.0.0"
        );
        assert_eq!(
            resolve_serve_host(None, None, None, None, "127.0.0.1"),
            "127.0.0.1"
        );
    }

    #[test]
    fn search_format_flag_defaults_to_gguf_and_maps_to_hf_format() {
        let default_cli = Cli::try_parse_from(["enif", "search", "qwen"]).unwrap();
        match default_cli.command {
            Commands::Search { format, .. } => {
                assert_eq!(format, CliSearchFormat::Gguf);
                assert_eq!(HfSearchFormat::from(format), HfSearchFormat::Gguf);
            }
            other => panic!("expected Search, got {other:?}"),
        }

        let st_cli =
            Cli::try_parse_from(["enif", "search", "qwen", "--format", "safetensors"]).unwrap();
        match st_cli.command {
            Commands::Search { format, .. } => {
                assert_eq!(format, CliSearchFormat::Safetensors);
                assert_eq!(HfSearchFormat::from(format), HfSearchFormat::Safetensors);
            }
            other => panic!("expected Search, got {other:?}"),
        }

        let mlx_cli = Cli::try_parse_from(["enif", "search", "qwen", "--format", "mlx"]).unwrap();
        match mlx_cli.command {
            Commands::Search { format, .. } => {
                assert_eq!(format, CliSearchFormat::Mlx);
                assert_eq!(HfSearchFormat::from(format), HfSearchFormat::Mlx);
            }
            other => panic!("expected Search, got {other:?}"),
        }
    }

    #[test]
    fn runtime_cli_parses_mlx_engine() {
        let install =
            Cli::try_parse_from(["enif", "runtime", "install", "--engine", "mlx"]).unwrap();
        match install.command {
            Commands::Runtime {
                action: RuntimeAction::Install { engine, .. },
            } => {
                assert_eq!(engine, CliEngine::Mlx);
                assert_eq!(ModelEngine::from(engine), ModelEngine::Mlx);
            }
            other => panic!("expected Runtime Install, got {other:?}"),
        }

        let rollback =
            Cli::try_parse_from(["enif", "runtime", "rollback", "--engine", "mlx"]).unwrap();
        match rollback.command {
            Commands::Runtime {
                action: RuntimeAction::Rollback { engine, .. },
            } => {
                assert_eq!(engine, CliEngine::Mlx);
                assert_eq!(ModelEngine::from(engine), ModelEngine::Mlx);
            }
            other => panic!("expected Runtime Rollback, got {other:?}"),
        }
    }
}
