use std::io::Write;
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use enif_core::{
    AppConfig, BackendPreference, KvCacheQuant, LoadPreset, MoeDirectIoMode, MoeOffloadMode,
    estimate_vram_fit, format_bytes, format_params, scan_model_directories,
};
use enif_hf::{HfClient, download_option_blocking};
use enif_hw::detect_hardware;
use enif_runtime::{RuntimeManager, discover_runtime, install_llama_cpp};
use enif_server::{EnifStatusResponse, ServerState, start_server};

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
    },
    /// Unload a loaded model slot (or all slots) to release VRAM.
    Unload {
        model: Option<String>,
        #[arg(long)]
        all: bool,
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
    /// Manage the llama.cpp inference runtime binaries.
    Runtime {
        #[command(subcommand)]
        action: RuntimeAction,
    },
}

#[derive(Debug, Subcommand)]
enum RuntimeAction {
    /// Inspect discovered llama-server runtime binaries.
    Status,
    /// Download and install the latest official llama.cpp prebuilt runtime for this OS & GPU.
    Install {
        #[arg(long, value_enum, default_value_t = CliBackend::Auto)]
        backend: CliBackend,
    },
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
    Q8_0,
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
    AllCpu,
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

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "enif=info,warn".into()),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();
    let config = AppConfig::load_or_default();
    let server_base = cli
        .server_url
        .unwrap_or_else(|| config.server.base_url())
        .trim_end_matches('/')
        .to_string();

    if let Err(err) = run(cli.command, config, &server_base).await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

async fn run(
    command: Commands,
    mut config: AppConfig,
    server_base: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    match command {
        Commands::Serve {
            host,
            port,
            cors,
            api_key,
            jit,
            idle_ttl,
            model,
        } => {
            if let Some(h) = host {
                config.server.host = h;
            }
            if let Some(p) = port {
                config.server.port = p;
            }
            if let Some(c) = cors {
                config.server.cors_enabled = c;
            }
            if let Some(k) = api_key {
                config.server.api_key = Some(k);
            }
            if let Some(j) = jit {
                config.server.jit_load = j;
            }
            if let Some(t) = idle_ttl {
                config.server.idle_ttl_secs = t;
            }

            let hw = detect_hardware();
            let models = scan_model_directories(&config.all_model_dirs());
            let runtime = RuntimeManager::new();
            let discovered = runtime.discover(&config, &hw);

            println!("Enif Local Model Server");
            println!(
                "  Endpoint : http://{}:{}/v1",
                config.server.host, config.server.port
            );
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
                discovered
                    .as_ref()
                    .map(|r| format!("{} ({:?})", r.path.display(), r.backend))
                    .unwrap_or_else(|| {
                        "NOT INSTALLED (run `enif runtime install`)".to_string()
                    })
            );
            println!(
                "  Library  : {} local GGUF model(s) in {}",
                models.len(),
                config.models_dir.display()
            );

            let state = ServerState::new(config.clone(), models.clone(), hw.clone(), runtime.clone());
            let mut log_rx = state.log_tx.subscribe();
            let handle = start_server(
                state.clone(),
                &config.server.host,
                config.server.port,
                config.server.cors_enabled,
            )
            .await?;

            if let Some(m_query) = model {
                if let Some(found) = models
                    .iter()
                    .find(|m| m.id.eq_ignore_ascii_case(&m_query) || m.id.contains(&m_query))
                {
                    println!("Pre-loading model '{}'...", found.id);
                    let preset = config.preset_for(&found.id);
                    runtime.load_model(found, preset, &config, &hw).await?;
                    println!("Loaded '{}'.", found.id);
                } else {
                    eprintln!("warning: startup model '{m_query}' not found in local library");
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
                    println!(
                        "[{}] {} {} -> {} | {} | {}ms {} {}",
                        entry.timestamp.format("%H:%M:%S"),
                        entry.method,
                        entry.path,
                        entry.status,
                        entry.model,
                        entry.duration_ms,
                        ttft,
                        tps
                    );
                }
            });

            println!("Press Ctrl+C to stop server and release VRAM.");
            tokio::signal::ctrl_c().await?;
            println!("\nShutting down Enif server...");
            handle.stop();
            runtime.unload_all().await;
            Ok(())
        }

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
                println!("Use `enif pull <org/repo>` or drop .gguf files into the models directory.");
                return Ok(());
            }

            println!(
                "{:<44} {:<10} {:<8} {:<10} {:<15}",
                "MODEL ID", "QUANT", "PARAMS", "SIZE", "VRAM FIT"
            );
            println!("{}", "-".repeat(92));
            for m in models {
                let preset = config.preset_for(&m.id);
                let est = estimate_vram_fit(
                    m.total_bytes,
                    m.metadata.as_ref(),
                    &preset,
                    hw.total_vram_bytes(),
                    hw.ram_total_bytes,
                );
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
                    est.fit.label()
                );
            }
            Ok(())
        }

        Commands::Ps => {
            let http = reqwest::Client::new();
            let resp = http.get(format!("{server_base}/enif/status")).send().await?;
            if !resp.status().is_success() {
                return Err(format!("Server returned {}", resp.status()).into());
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
        } => {
            let mut preset: LoadPreset = config.preset_for(&model);
            if let Some(ngl) = gpu_layers {
                preset.gpu_layers = Some(ngl);
            }
            if let Some(c) = ctx {
                preset.context_length = c;
            }
            if let Some(kv) = kv_quant {
                let q = KvCacheQuant::from(kv);
                preset.kv_cache_k = q;
                preset.kv_cache_v = q;
            }
            if no_flash_attention {
                preset.flash_attention = false;
            }
            if let Some(offload) = moe_offload {
                preset.moe_offload = MoeOffloadMode::from(offload);
            }
            if let Some(n) = moe_cpu_layers {
                preset.moe_cpu_layers = Some(n);
            }
            if let Some(mib) = moe_cache_mib {
                preset.moe_cache_mib = Some(mib);
            }
            if let Some(share) = moe_cache_cpu_share {
                preset.moe_cache_cpu_share = Some(share.clamp(0.0, 1.0));
            }
            if let Some(dio) = moe_direct_io {
                preset.moe_direct_io = MoeDirectIoMode::from(dio);
            }

            let http = reqwest::Client::new();
            let resp = http
                .post(format!("{server_base}/enif/models/load"))
                .json(&serde_json::json!({
                    "model_id": model,
                    "preset": preset
                }))
                .send()
                .await?;
            if !resp.status().is_success() {
                let body = resp.text().await.unwrap_or_default();
                return Err(format!("Load failed: {body}").into());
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
            let http = reqwest::Client::new();
            let resp = http
                .post(format!("{server_base}/enif/models/unload"))
                .json(&serde_json::json!({
                    "model_id": model,
                    "all": all
                }))
                .send()
                .await?;
            if !resp.status().is_success() {
                let body = resp.text().await.unwrap_or_default();
                return Err(format!("Unload failed: {body}").into());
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
            println!("Inspecting GGUF files in '{repo}'...");
            let options = client.list_gguf_files(&repo).await?;
            let candidates: Vec<_> = options
                .into_iter()
                .filter(|o| !o.is_mmproj && !o.is_auxiliary)
                .collect();
            if candidates.is_empty() {
                return Err(format!("No .gguf files found in repository '{repo}'").into());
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
                fit.fit.label()
            );

            let files = download_option_blocking(&client, &chosen, &config.models_dir, |done, total, speed| {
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
            })
            .await?;
            println!("\nSaved {} file(s) to {}", files.len(), config.models_dir.display());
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
                        if g.is_integrated { "Integrated" } else { "Discrete" }
                    );
                }
            }
            Ok(())
        }

        Commands::Runtime { action } => {
            let hw = detect_hardware();
            match action {
                RuntimeAction::Status => {
                    match discover_runtime(&config, &hw) {
                        Some(bin) => {
                            println!("Found llama-server:");
                            println!("  Path    : {}", bin.path.display());
                            println!("  Backend : {}", bin.backend.label());
                            println!("  Source  : {:?}", bin.source);
                            if let Some(v) = bin.version {
                                println!("  Release : {v}");
                            }
                        }
                        None => {
                            println!("No llama-server binary found.");
                            println!(
                                "Recommended backend for this machine: {}",
                                hw.recommended_backend.label()
                            );
                            println!("Run `enif runtime install` to download the latest official binary.");
                        }
                    }
                    Ok(())
                }
                RuntimeAction::Install { backend } => {
                    let pref = hw.resolve_backend(BackendPreference::from(backend));
                    println!(
                        "Installing official llama.cpp runtime ({}) into {}...",
                        pref.label(),
                        config.runtime_dir.display()
                    );
                    let bin = install_llama_cpp(pref, &config.runtime_dir, |done, total, msg| {
                        if total > 0 {
                            let pct = (done as f64 / total as f64) * 100.0;
                            print!("\r  {msg} {pct:5.1}% ({} / {})   ", format_bytes(done), format_bytes(total));
                        } else {
                            print!("\r  {msg}   ");
                        }
                        let _ = std::io::stdout().flush();
                    })
                    .await?;
                    println!(
                        "\nInstalled {} ({})",
                        bin.path.display(),
                        bin.version.as_deref().unwrap_or("latest")
                    );
                    Ok(())
                }
            }
        }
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
