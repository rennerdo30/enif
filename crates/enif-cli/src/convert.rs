//! `enif quantize` and `enif convert`: plan, run and follow model conversion jobs on the server.

use std::error::Error;
use std::path::PathBuf;
use std::time::Duration;

use clap::{Args, Subcommand, ValueEnum};
use enif_core::{QuantPlanEstimate, QuantRecipe, format_bytes};
use enif_runtime::{ConverterInstallStatus, ConverterToolStatus, ConverterToolsStatus};
use enif_server::converter::{ConvertJobStatus, ConvertPhase};

use crate::unauthorized_hint;

const POLL_INTERVAL: Duration = Duration::from_millis(1500);
const INSTALL_IDLE_POLL_LIMIT: u32 = 3;
const PERCENT_SCALE: f32 = 100.0;

type CliResult<T> = Result<T, Box<dyn Error>>;

/// Quantization strategy passed to the server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliQuantRecipe {
    #[value(alias = "fit_server")]
    FitServer,
    Standard,
    #[value(alias = "smart_moe_dynamic")]
    SmartMoeDynamic,
}

impl CliQuantRecipe {
    fn as_api_str(self) -> &'static str {
        match self {
            Self::FitServer => "fit_server",
            Self::Standard => "standard",
            Self::SmartMoeDynamic => "smart_moe_dynamic",
        }
    }
}

/// Intermediate GGUF tensor format when converting from Safetensors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum CliOutType {
    #[default]
    #[value(alias = "q8_0")]
    Q8_0,
    Bf16,
    F16,
    F32,
}

impl CliOutType {
    fn as_api_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }
}

/// Converter toolchain to install.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliConverterTool {
    Gguf,
    Mlx,
}

impl CliConverterTool {
    fn as_api_str(self) -> &'static str {
        match self {
            Self::Gguf => "gguf_converter",
            Self::Mlx => "mlx_converter",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Gguf => "GGUF converter",
            Self::Mlx => "MLX converter",
        }
    }
}

/// Arguments for `enif quantize`.
#[derive(Debug, Args)]
pub struct QuantizeArgs {
    /// Local GGUF model id to quantize.
    pub model: String,
    /// Target quantization (e.g. `Q4_K_M`, `Q5_K_M`, `IQ4_XS`). Defaults the recipe to `standard` when `--recipe` is omitted.
    #[arg(long)]
    pub quant: Option<String>,
    /// Quantization recipe (`fit-server`, `standard`, or `smart-moe-dynamic`).
    #[arg(long, value_enum)]
    pub recipe: Option<CliQuantRecipe>,
    /// Compute an importance matrix with `llama-imatrix` before quantizing.
    #[arg(long)]
    pub imatrix: bool,
    /// Path to a calibration text file for `llama-imatrix` (implies `--imatrix`).
    #[arg(long)]
    pub calibration_file: Option<PathBuf>,
    /// Worker thread count for conversion/quantization tools.
    #[arg(long)]
    pub threads: Option<u32>,
    /// Allow requantizing an already lossy GGUF model.
    #[arg(long)]
    pub allow_requantize: bool,
    /// Delete the source GGUF file after the output is verified.
    #[arg(long)]
    pub delete_source: bool,
    /// Optional output model name override.
    #[arg(long)]
    pub output: Option<String>,
    /// Target cluster worker node name (optional; defaults to the server itself).
    #[arg(long)]
    pub node: Option<String>,
    /// Print the conversion plan, disk estimate and warnings without starting a job.
    #[arg(long)]
    pub plan: bool,
}

/// Subcommands for `enif convert`.
#[derive(Debug, Subcommand)]
pub enum ConvertAction {
    /// Convert a Hugging Face or local Safetensors checkpoint to GGUF (and optionally quantize it).
    ///
    /// When `--quant` or `--recipe` is provided, the intermediate GGUF is quantized afterward;
    /// otherwise only the `--out-type` GGUF conversion runs.
    Gguf(ConvertGgufArgs),
    /// Convert a Hugging Face or local Safetensors checkpoint to MLX format (Apple Silicon macOS).
    Mlx(ConvertMlxArgs),
    /// Show the active or most recent conversion job.
    Status {
        /// Target cluster worker node name (optional; defaults to the server itself).
        #[arg(long)]
        node: Option<String>,
    },
    /// Cancel the active conversion job.
    Stop {
        /// Target cluster worker node name (optional; defaults to the server itself).
        #[arg(long)]
        node: Option<String>,
    },
    /// Show installed converter tools and platform support.
    Tools {
        /// Target cluster worker node name (optional; defaults to the server itself).
        #[arg(long)]
        node: Option<String>,
    },
    /// Install a converter toolchain on the server (`gguf` or `mlx`).
    Install {
        /// Tool to install (`gguf` or `mlx`).
        #[arg(value_enum)]
        tool: CliConverterTool,
        /// Target cluster worker node name (optional; defaults to the server itself).
        #[arg(long)]
        node: Option<String>,
    },
}

/// Arguments for `enif convert gguf`.
#[derive(Debug, Args)]
pub struct ConvertGgufArgs {
    /// Hugging Face repository id (e.g. `Qwen/Qwen2.5-7B-Instruct`) or local directory with `--local`.
    pub source: String,
    /// Treat `<source>` as a local directory path on the server instead of a Hugging Face repo id.
    #[arg(long)]
    pub local: bool,
    /// Hugging Face revision (branch, tag, commit SHA, or `refs/pr/<n>`).
    #[arg(long)]
    pub revision: Option<String>,
    /// Intermediate GGUF tensor type (`q8_0`, `bf16`, `f16`, or `f32`).
    #[arg(long, value_enum, default_value_t = CliOutType::Q8_0)]
    pub out_type: CliOutType,
    /// Final quantization type (e.g. `Q4_K_M`). Enables post-conversion quantization.
    #[arg(long)]
    pub quant: Option<String>,
    /// Quantization recipe (`fit-server`, `standard`, or `smart-moe-dynamic`). Enables post-conversion quantization.
    #[arg(long, value_enum)]
    pub recipe: Option<CliQuantRecipe>,
    /// Compute an importance matrix with `llama-imatrix` before quantizing.
    #[arg(long)]
    pub imatrix: bool,
    /// Path to a calibration text file for `llama-imatrix` (implies `--imatrix`).
    #[arg(long)]
    pub calibration_file: Option<PathBuf>,
    /// Worker thread count for conversion/quantization tools.
    #[arg(long)]
    pub threads: Option<u32>,
    /// Keep the intermediate GGUF after post-conversion quantization finishes.
    #[arg(long)]
    pub keep_intermediate: bool,
    /// Keep the downloaded Safetensors source directory after conversion finishes.
    #[arg(long)]
    pub keep_source: bool,
    /// Optional output model name override.
    #[arg(long)]
    pub output: Option<String>,
    /// Target cluster worker node name (optional; defaults to the server itself).
    #[arg(long)]
    pub node: Option<String>,
    /// Print the conversion plan, disk estimate and warnings without starting a job.
    #[arg(long)]
    pub plan: bool,
}

/// Arguments for `enif convert mlx`.
#[derive(Debug, Args)]
pub struct ConvertMlxArgs {
    /// Hugging Face repository id or local directory with `--local`.
    pub source: String,
    /// Treat `<source>` as a local directory path on the server instead of a Hugging Face repo id.
    #[arg(long)]
    pub local: bool,
    /// Hugging Face revision (branch, tag, commit SHA, or `refs/pr/<n>`).
    #[arg(long)]
    pub revision: Option<String>,
    /// MLX quantization bit width (2, 3, 4, 6, or 8).
    #[arg(long, default_value_t = 4)]
    pub bits: u8,
    /// MLX quantization group size (32, 64, or 128).
    #[arg(long, default_value_t = 64)]
    pub group_size: u32,
    /// Optional MLX floating-point dtype (`float16`, `bfloat16`, or `float32`).
    #[arg(long)]
    pub dtype: Option<String>,
    /// Keep the downloaded Safetensors source directory after conversion finishes.
    #[arg(long)]
    pub keep_source: bool,
    /// Optional output model name override.
    #[arg(long)]
    pub output: Option<String>,
    /// Target cluster worker node name (optional; defaults to the server itself).
    #[arg(long)]
    pub node: Option<String>,
    /// Print the conversion plan, disk estimate and warnings without starting a job.
    #[arg(long)]
    pub plan: bool,
}

pub async fn run_quantize(
    http: &reqwest::Client,
    server: &str,
    args: QuantizeArgs,
) -> CliResult<()> {
    let plan_only = args.plan;
    let node = args.node.clone();
    let payload = build_quantize_payload(&args);
    run_or_plan(http, server, node.as_deref(), payload, plan_only).await
}

pub async fn run_convert(
    http: &reqwest::Client,
    server: &str,
    action: ConvertAction,
) -> CliResult<()> {
    match action {
        ConvertAction::Gguf(args) => {
            let quantize_after = args.quant.is_some() || args.recipe.is_some();
            if !quantize_after
                && (args.imatrix || args.calibration_file.is_some() || args.keep_intermediate)
            {
                return Err(
                    "--imatrix, --calibration-file, and --keep-intermediate require --quant or --recipe"
                        .into(),
                );
            }
            let plan_only = args.plan;
            let node = args.node.clone();
            let payload = build_convert_gguf_payload(&args);
            run_or_plan(http, server, node.as_deref(), payload, plan_only).await
        }
        ConvertAction::Mlx(args) => {
            let plan_only = args.plan;
            let node = args.node.clone();
            let payload = build_convert_mlx_payload(&args);
            run_or_plan(http, server, node.as_deref(), payload, plan_only).await
        }
        ConvertAction::Status { node } => match fetch_job(http, server, node.as_deref()).await? {
            Some(job) => {
                print_status(&job, node.as_deref());
                Ok(())
            }
            None => {
                match normalize_node(node.as_deref()) {
                    Some(n) => println!("No conversion job on node '{n}' since it started."),
                    None => println!("No conversion job since the server started."),
                }
                Ok(())
            }
        },
        ConvertAction::Stop { node } => {
            let url = convert_url(server, "/api/convert", node.as_deref());
            send(http.delete(url), "Stop").await?;
            match normalize_node(node.as_deref()) {
                Some(n) => {
                    println!("Cancellation requested for the active conversion job on node '{n}'.");
                }
                None => println!("Cancellation requested for the active conversion job."),
            }
            Ok(())
        }
        ConvertAction::Tools { node } => {
            let url = convert_url(server, "/api/convert/tools", node.as_deref());
            let tools: ConverterToolsStatus = send(http.get(url), "Tools").await?.json().await?;
            if let Some(n) = normalize_node(node.as_deref()) {
                println!("Target node    : {n}");
            }
            print_tools(&tools);
            Ok(())
        }
        ConvertAction::Install { tool, node } => {
            install_tool(http, server, tool, node.as_deref()).await
        }
    }
}

async fn run_or_plan(
    http: &reqwest::Client,
    server: &str,
    node: Option<&str>,
    mut payload: serde_json::Value,
    plan_only: bool,
) -> CliResult<()> {
    let target_node = normalize_node(node);
    attach_node_field(&mut payload, target_node);

    if plan_only {
        let url = convert_url(server, "/api/convert/plan", target_node);
        let estimate: QuantPlanEstimate = send(http.post(url).json(&payload), "Plan")
            .await?
            .json()
            .await?;
        if let Some(n) = target_node {
            println!("Target node       : {n}");
        }
        print_plan(&estimate);
        return Ok(());
    }

    let url = convert_url(server, "/api/convert", target_node);
    let started: ConvertJobStatus = send(http.post(url).json(&payload), "Convert")
        .await?
        .json()
        .await?;
    match target_node {
        Some(n) => println!(
            "Started conversion {} on node '{n}' ({} -> {}).",
            started.id, started.source_label, started.target_label
        ),
        None => println!(
            "Started conversion {} ({} -> {}).",
            started.id, started.source_label, started.target_label
        ),
    }
    println!("Press Ctrl+C to cancel.\n");

    let final_status = follow_job(http, server, target_node, &started).await?;
    println!();
    match final_status.phase {
        ConvertPhase::Done => {
            println!("Finished: {}", final_status.target_label);
            if let Some(path) = &final_status.output_path {
                println!("Output  : {}", path.display());
            }
            if let Some(bytes) = final_status.output_bytes {
                println!("Size    : {}", format_bytes(bytes));
            }
            Ok(())
        }
        ConvertPhase::Cancelled => Err("Conversion was cancelled.".into()),
        ConvertPhase::Failed => Err(final_status
            .error
            .unwrap_or_else(|| "Conversion failed.".into())
            .into()),
        _ => Ok(()),
    }
}

async fn follow_job(
    http: &reqwest::Client,
    server: &str,
    node: Option<&str>,
    initial: &ConvertJobStatus,
) -> CliResult<ConvertJobStatus> {
    let mut last_phase = None;
    let mut last_step = String::new();
    let mut last_pct: Option<u32> = None;
    let mut last_printed_tail: Vec<String> = Vec::new();
    let mut cancel_sent = false;

    print_progress_if_changed(
        initial,
        &mut last_phase,
        &mut last_step,
        &mut last_pct,
        &mut last_printed_tail,
    );
    if is_terminal_phase(initial.phase) {
        return Ok(initial.clone());
    }

    loop {
        tokio::select! {
            () = tokio::time::sleep(POLL_INTERVAL) => {}
            _ = tokio::signal::ctrl_c(), if !cancel_sent => {
                println!("Cancelling…");
                let cancel_url = convert_url(server, "/api/convert", node);
                send(http.delete(cancel_url), "Cancel").await?;
                cancel_sent = true;
            }
        }
        let status = fetch_job(http, server, node)
            .await?
            .ok_or("The conversion job disappeared (did the server restart?)")?;
        print_progress_if_changed(
            &status,
            &mut last_phase,
            &mut last_step,
            &mut last_pct,
            &mut last_printed_tail,
        );
        if is_terminal_phase(status.phase) {
            return Ok(status);
        }
    }
}

fn new_log_lines<'a>(prev_tail: &[String], current: &'a [String]) -> &'a [String] {
    if prev_tail.is_empty() || current.is_empty() {
        return current;
    }
    let max_overlap = prev_tail.len().min(current.len());
    for overlap in (1..=max_overlap).rev() {
        if prev_tail[prev_tail.len() - overlap..] == current[..overlap] {
            return &current[overlap..];
        }
    }
    current
}

fn print_progress_if_changed(
    status: &ConvertJobStatus,
    last_phase: &mut Option<ConvertPhase>,
    last_step: &mut String,
    last_pct: &mut Option<u32>,
    last_printed_tail: &mut Vec<String>,
) {
    let pct = (status.progress.clamp(0.0, 1.0) * PERCENT_SCALE).round() as u32;
    let changed = *last_phase != Some(status.phase)
        || *last_step != status.step_label
        || *last_pct != Some(pct);
    if changed {
        let step = if status.step_label.trim().is_empty() {
            String::new()
        } else {
            format!(" — {}", status.step_label.trim())
        };
        println!("[{}] {:>3}%{step}", phase_label(status.phase), pct);
        *last_phase = Some(status.phase);
        last_step.clone_from(&status.step_label);
        *last_pct = Some(pct);
    }
    for line in new_log_lines(last_printed_tail, &status.logs) {
        println!("  | {line}");
    }
    if !status.logs.is_empty() {
        last_printed_tail.clone_from(&status.logs);
    }
}

fn parse_install_state(
    state: &serde_json::Value,
    tool: CliConverterTool,
) -> CliResult<(ConverterInstallStatus, bool)> {
    let snap = state.get("snapshot").unwrap_or(state);
    let install: ConverterInstallStatus = snap
        .get("converter_install")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    let tool_installed = snap
        .get("converter_tools")
        .cloned()
        .and_then(|v| serde_json::from_value::<ConverterToolsStatus>(v).ok())
        .is_some_and(|tools| match tool {
            CliConverterTool::Gguf => tools.gguf_converter.installed,
            CliConverterTool::Mlx => tools.mlx_converter.installed,
        });
    Ok((install, tool_installed))
}

async fn install_tool(
    http: &reqwest::Client,
    server: &str,
    tool: CliConverterTool,
    node: Option<&str>,
) -> CliResult<()> {
    let target_node = normalize_node(node);
    let expected_kind = match tool {
        CliConverterTool::Gguf => enif_runtime::ConverterToolKind::GgufConverter,
        CliConverterTool::Mlx => enif_runtime::ConverterToolKind::MlxConverter,
    };
    let mut body = serde_json::json!({ "kind": tool.as_api_str() });
    attach_node_field(&mut body, target_node);
    let url = convert_url(server, "/api/convert/tools/install", target_node);
    send(http.post(url).json(&body), "Install").await?;

    if let Some(n) = target_node {
        println!(
            "Installing {} on node '{n}' (via {server})...",
            tool.label()
        );
        println!("Install request accepted on node '{n}'.");
        println!("Check progress with: enif convert tools --node '{n}'");
        return Ok(());
    }

    println!("Installing {} on {server}...", tool.label());

    let mut saw_active = false;
    let mut idle_polls = 0u32;
    let mut last_message = String::new();
    let mut last_pct: Option<u32> = None;

    loop {
        tokio::time::sleep(POLL_INTERVAL).await;
        let state: serde_json::Value =
            send(http.get(format!("{server}/api/state")), "Install status")
                .await?
                .json()
                .await?;
        let (install, tool_installed) = parse_install_state(&state, tool)?;
        let matches_kind = install.kind == Some(expected_kind);

        if matches_kind {
            let pct = if install.total > 0 {
                Some(
                    ((install.downloaded as f64 / install.total as f64).clamp(0.0, 1.0) * 100.0)
                        as u32,
                )
            } else {
                None
            };
            if !install.message.is_empty() && (install.message != last_message || pct != last_pct) {
                match pct {
                    Some(p) => println!(
                        "[{p:>3}%] {} ({} / {})",
                        install.message,
                        format_bytes(install.downloaded),
                        format_bytes(install.total)
                    ),
                    None => println!("{}", install.message),
                }
                last_message.clone_from(&install.message);
                last_pct = pct;
            }

            if install.active {
                saw_active = true;
                idle_polls = 0;
                continue;
            }
            if let Some(err) = install.error {
                return Err(format!("{} install failed: {err}", tool.label()).into());
            }
            if saw_active || tool_installed {
                println!("{} installed.", tool.label());
                return Ok(());
            }
        }
        idle_polls += 1;
        if idle_polls >= INSTALL_IDLE_POLL_LIMIT {
            return Err(format!(
                "{} install did not start or report status; check `enif convert tools`.",
                tool.label()
            )
            .into());
        }
    }
}

fn build_quantize_payload(args: &QuantizeArgs) -> serde_json::Value {
    let recipe = args.recipe.unwrap_or(if args.quant.is_some() {
        CliQuantRecipe::Standard
    } else {
        CliQuantRecipe::FitServer
    });
    let imatrix_enabled = args.imatrix || args.calibration_file.is_some();
    let mut obj = serde_json::json!({
        "kind": "quantize_gguf",
        "model_id": args.model,
        "out_type": "q8_0",
        "quantize_after": true,
        "recipe": recipe.as_api_str(),
        "tensor_type_rules": [],
        "imatrix": {
            "enabled": imatrix_enabled,
        },
        "mlx": {
            "bits": 4,
            "group_size": 64,
        },
        "allow_requantize": args.allow_requantize,
        "delete_source": args.delete_source,
        "keep_intermediate": false,
        "keep_source_download": false,
    });
    set_optional_str(&mut obj, "quant", args.quant.as_deref());
    set_optional_u32(&mut obj, "threads", args.threads);
    set_optional_str(&mut obj, "output_name", args.output.as_deref());
    if let Some(path) = &args.calibration_file
        && let Some(imatrix) = obj
            .get_mut("imatrix")
            .and_then(serde_json::Value::as_object_mut)
    {
        imatrix.insert(
            "calibration_file".into(),
            serde_json::json!(path.to_string_lossy()),
        );
    }
    obj
}

fn build_convert_gguf_payload(args: &ConvertGgufArgs) -> serde_json::Value {
    let quantize_after = args.quant.is_some() || args.recipe.is_some();
    let recipe = args.recipe.unwrap_or(if args.quant.is_some() {
        CliQuantRecipe::Standard
    } else if quantize_after {
        CliQuantRecipe::FitServer
    } else {
        CliQuantRecipe::Standard
    });
    let imatrix_enabled = args.imatrix || args.calibration_file.is_some();
    let mut obj = serde_json::json!({
        "kind": "safetensors_to_gguf",
        "source": build_source(&args.source, args.local, args.revision.as_deref()),
        "out_type": args.out_type.as_api_str(),
        "quantize_after": quantize_after,
        "recipe": recipe.as_api_str(),
        "tensor_type_rules": [],
        "imatrix": {
            "enabled": imatrix_enabled,
        },
        "mlx": {
            "bits": 4,
            "group_size": 64,
        },
        "allow_requantize": false,
        "delete_source": false,
        "keep_intermediate": args.keep_intermediate,
        "keep_source_download": args.keep_source,
    });
    set_optional_str(&mut obj, "quant", args.quant.as_deref());
    set_optional_u32(&mut obj, "threads", args.threads);
    set_optional_str(&mut obj, "output_name", args.output.as_deref());
    if let Some(path) = &args.calibration_file
        && let Some(imatrix) = obj
            .get_mut("imatrix")
            .and_then(serde_json::Value::as_object_mut)
    {
        imatrix.insert(
            "calibration_file".into(),
            serde_json::json!(path.to_string_lossy()),
        );
    }
    obj
}

fn build_convert_mlx_payload(args: &ConvertMlxArgs) -> serde_json::Value {
    let mut obj = serde_json::json!({
        "kind": "safetensors_to_mlx",
        "source": build_source(&args.source, args.local, args.revision.as_deref()),
        "out_type": "q8_0",
        "quantize_after": false,
        "recipe": "standard",
        "tensor_type_rules": [],
        "imatrix": {
            "enabled": false,
        },
        "mlx": {
            "bits": args.bits,
            "group_size": args.group_size,
        },
        "allow_requantize": false,
        "delete_source": false,
        "keep_intermediate": false,
        "keep_source_download": args.keep_source,
    });
    set_optional_str(&mut obj, "output_name", args.output.as_deref());
    if let Some(dtype) = args.dtype.as_deref()
        && let Some(mlx) = obj
            .get_mut("mlx")
            .and_then(serde_json::Value::as_object_mut)
    {
        mlx.insert("dtype".into(), serde_json::json!(dtype));
    }
    obj
}

fn build_source(source: &str, local: bool, revision: Option<&str>) -> serde_json::Value {
    if local {
        serde_json::json!({
            "type": "local_dir",
            "path": source,
        })
    } else {
        let mut obj = serde_json::json!({
            "type": "hugging_face",
            "repo_id": source,
        });
        if let Some(rev) = revision.map(str::trim).filter(|r| !r.is_empty())
            && let Some(map) = obj.as_object_mut()
        {
            map.insert("revision".into(), serde_json::json!(rev));
        }
        obj
    }
}

fn set_optional_str(target: &mut serde_json::Value, key: &str, value: Option<&str>) {
    if let Some(val) = value
        && let Some(map) = target.as_object_mut()
    {
        map.insert(key.into(), serde_json::json!(val));
    }
}

fn set_optional_u32(target: &mut serde_json::Value, key: &str, value: Option<u32>) {
    if let Some(val) = value
        && let Some(map) = target.as_object_mut()
    {
        map.insert(key.into(), serde_json::json!(val));
    }
}

fn print_plan(estimate: &QuantPlanEstimate) {
    println!("Recommended quant : {}", estimate.recommended_quant);
    println!("Recipe            : {}", recipe_label(estimate.recipe));
    println!(
        "Est. output size  : {}",
        format_bytes(estimate.estimated_output_bytes)
    );
    println!(
        "Peak scratch size : {}",
        format_bytes(estimate.estimated_peak_scratch_bytes)
    );
    let disk_status = if estimate.disk_space_ok {
        "ok"
    } else {
        "insufficient"
    };
    match estimate.available_disk_bytes {
        Some(avail) => println!(
            "Available disk    : {} ({disk_status})",
            format_bytes(avail)
        ),
        None => println!("Available disk    : unknown ({disk_status})"),
    }
    println!("VRAM fit          : {}", estimate.estimated_fit.label());
    if !estimate.tensor_type_rules.is_empty() {
        println!("Tensor rules:");
        for rule in &estimate.tensor_type_rules {
            println!("  {}={}", rule.pattern, rule.quant_type);
        }
    }
    if !estimate.warnings.is_empty() {
        println!("Warnings:");
        for warning in &estimate.warnings {
            println!("  - {warning}");
        }
    }
}

fn print_status(job: &ConvertJobStatus, node: Option<&str>) {
    let pct = (job.progress.clamp(0.0, 1.0) * PERCENT_SCALE).round() as u32;
    if let Some(n) = normalize_node(node) {
        println!("Node    : {n}");
    }
    println!("Job     : {} ({})", job.id, phase_label(job.phase));
    println!("Route   : {} -> {}", job.source_label, job.target_label);
    println!("Progress: {pct}%");
    if !job.step_label.trim().is_empty() {
        println!("Step    : {}", job.step_label);
    }
    if let Some(path) = &job.output_path {
        println!("Output  : {}", path.display());
    }
    if let Some(bytes) = job.output_bytes {
        println!("Size    : {}", format_bytes(bytes));
    }
    if let Some(err) = &job.error {
        println!("Error   : {err}");
    }
    if !job.logs.is_empty() {
        println!("Logs:");
        for line in &job.logs {
            println!("  | {line}");
        }
    }
}

fn print_tools(tools: &ConverterToolsStatus) {
    let bin = |path: &Option<PathBuf>| {
        path.as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "not found".into())
    };
    println!("llama-quantize : {}", bin(&tools.llama_quantize));
    println!("llama-imatrix  : {}", bin(&tools.llama_imatrix));
    print_tool_entry("gguf converter", &tools.gguf_converter);
    print_tool_entry("mlx converter", &tools.mlx_converter);
}

fn print_tool_entry(label: &str, tool: &ConverterToolStatus) {
    let state = if !tool.supported {
        match &tool.unsupported_reason {
            Some(reason) => format!("unsupported ({reason})"),
            None => "unsupported".into(),
        }
    } else if tool.installed {
        match &tool.version {
            Some(ver) => format!("installed ({ver})"),
            None => "installed".into(),
        }
    } else {
        "not installed".into()
    };
    println!("{label:<15}: {state}");
    if let Some(path) = &tool.python_path {
        println!("  python       : {}", path.display());
    }
    if let Some(path) = &tool.script_path {
        println!("  script       : {}", path.display());
    }
    if let Some(path) = &tool.uv_path {
        println!("  uv           : {}", path.display());
    }
}

fn recipe_label(recipe: QuantRecipe) -> &'static str {
    match recipe {
        QuantRecipe::FitServer => "fit-server",
        QuantRecipe::Standard => "standard",
        QuantRecipe::SmartMoeDynamic => "smart-moe-dynamic",
        QuantRecipe::Custom => "custom",
    }
}

fn phase_label(phase: ConvertPhase) -> &'static str {
    match phase {
        ConvertPhase::Queued => "queued",
        ConvertPhase::Downloading => "downloading",
        ConvertPhase::Converting => "converting",
        ConvertPhase::Imatrix => "imatrix",
        ConvertPhase::Quantizing => "quantizing",
        ConvertPhase::Verifying => "verifying",
        ConvertPhase::Done => "done",
        ConvertPhase::Cancelled => "cancelled",
        ConvertPhase::Failed => "failed",
    }
}

fn is_terminal_phase(phase: ConvertPhase) -> bool {
    matches!(
        phase,
        ConvertPhase::Done | ConvertPhase::Cancelled | ConvertPhase::Failed
    )
}

fn normalize_node(node: Option<&str>) -> Option<&str> {
    node.map(str::trim).filter(|s| !s.is_empty())
}

fn percent_encode_query_value(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            use std::fmt::Write;
            let _ = write!(&mut out, "%{byte:02X}");
        }
    }
    out
}

fn convert_url(server: &str, path: &str, node: Option<&str>) -> String {
    match normalize_node(node) {
        Some(n) => format!("{server}{path}?node={}", percent_encode_query_value(n)),
        None => format!("{server}{path}"),
    }
}

fn attach_node_field(payload: &mut serde_json::Value, node: Option<&str>) {
    if let Some(n) = normalize_node(node)
        && let Some(map) = payload.as_object_mut()
    {
        map.insert("node".into(), serde_json::json!(n));
    }
}

async fn fetch_job(
    http: &reqwest::Client,
    server: &str,
    node: Option<&str>,
) -> CliResult<Option<ConvertJobStatus>> {
    let url = convert_url(server, "/api/convert", node);
    Ok(send(http.get(url), "Status").await?.json().await?)
}

/// Sends a request and turns an error status into a readable error.
async fn send(request: reqwest::RequestBuilder, what: &str) -> CliResult<reqwest::Response> {
    let response = request.send().await?;
    if response.status().is_success() {
        return Ok(response);
    }
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    let message = serde_json::from_str::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_string))
        .unwrap_or(body);
    Err(format!("{what} failed: {message}{}", unauthorized_hint(status)).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_payload_sets_quantize_after_only_when_quant_or_recipe_given() {
        let bare = ConvertGgufArgs {
            source: "org/model".into(),
            local: false,
            revision: None,
            out_type: CliOutType::Bf16,
            quant: None,
            recipe: None,
            imatrix: false,
            calibration_file: None,
            threads: None,
            keep_intermediate: false,
            keep_source: false,
            output: None,
            node: None,
            plan: false,
        };
        let p = build_convert_gguf_payload(&bare);
        assert_eq!(p["kind"], "safetensors_to_gguf");
        assert_eq!(p["quantize_after"], false);
        assert_eq!(p["out_type"], "bf16");
        assert_eq!(p["source"]["type"], "hugging_face");
        assert_eq!(p["source"]["repo_id"], "org/model");
        assert!(p["source"].get("revision").is_none());

        let with_rev = ConvertGgufArgs {
            source: "org/model".into(),
            local: false,
            revision: Some("  refs/pr/7  ".into()),
            out_type: CliOutType::Bf16,
            quant: None,
            recipe: None,
            imatrix: false,
            calibration_file: None,
            threads: None,
            keep_intermediate: false,
            keep_source: false,
            output: None,
            node: None,
            plan: false,
        };
        let pr = build_convert_gguf_payload(&with_rev);
        assert_eq!(pr["source"]["revision"], "refs/pr/7");

        let blank_rev = ConvertGgufArgs {
            revision: Some("   ".into()),
            ..with_rev
        };
        let pb = build_convert_gguf_payload(&blank_rev);
        assert!(pb["source"].get("revision").is_none());

        let with_quant = ConvertGgufArgs {
            local: true,
            source: "/models/raw".into(),
            quant: Some("Q4_K_M".into()),
            ..bare
        };
        let p2 = build_convert_gguf_payload(&with_quant);
        assert_eq!(p2["quantize_after"], true);
        assert_eq!(p2["recipe"], "standard");
        assert_eq!(p2["quant"], "Q4_K_M");
        assert_eq!(p2["source"]["type"], "local_dir");
        assert_eq!(p2["source"]["path"], "/models/raw");
        assert!(p2["source"].get("revision").is_none());
    }

    #[test]
    fn quantize_payload_defaults_recipe_based_on_quant_flag() {
        let auto = QuantizeArgs {
            model: "llama-f16".into(),
            quant: None,
            recipe: None,
            imatrix: false,
            calibration_file: None,
            threads: Some(8),
            allow_requantize: false,
            delete_source: true,
            output: Some("llama-fit".into()),
            node: None,
            plan: true,
        };
        let p = build_quantize_payload(&auto);
        assert_eq!(p["kind"], "quantize_gguf");
        assert_eq!(p["model_id"], "llama-f16");
        assert_eq!(p["recipe"], "fit_server");
        assert_eq!(p["threads"], 8);
        assert_eq!(p["delete_source"], true);
        assert_eq!(p["output_name"], "llama-fit");

        let explicit = QuantizeArgs {
            quant: Some("IQ4_XS".into()),
            calibration_file: Some(PathBuf::from("calib.txt")),
            ..auto
        };
        let p2 = build_quantize_payload(&explicit);
        assert_eq!(p2["recipe"], "standard");
        assert_eq!(p2["quant"], "IQ4_XS");
        assert_eq!(p2["imatrix"]["enabled"], true);
        assert_eq!(p2["imatrix"]["calibration_file"], "calib.txt");
    }

    #[test]
    fn mlx_payload_includes_options() {
        let args = ConvertMlxArgs {
            source: "org/repo".into(),
            local: false,
            revision: Some("v2.0".into()),
            bits: 8,
            group_size: 128,
            dtype: Some("bfloat16".into()),
            keep_source: true,
            output: None,
            node: None,
            plan: false,
        };
        let p = build_convert_mlx_payload(&args);
        assert_eq!(p["kind"], "safetensors_to_mlx");
        assert_eq!(p["source"]["revision"], "v2.0");
        assert_eq!(p["mlx"]["bits"], 8);
        assert_eq!(p["mlx"]["group_size"], 128);
        assert_eq!(p["mlx"]["dtype"], "bfloat16");
        assert_eq!(p["keep_source_download"], true);
    }

    #[test]
    fn parse_install_state_unwraps_snapshot_envelope() {
        let payload = serde_json::json!({
            "snapshot": {
                "converter_install": {
                    "active": true,
                    "kind": "gguf_converter",
                    "downloaded": 50,
                    "total": 100,
                    "message": "Installing packages...",
                    "error": null
                },
                "converter_tools": {
                    "llama_quantize": null,
                    "llama_imatrix": null,
                    "gguf_converter": {
                        "kind": "gguf_converter",
                        "supported": true,
                        "unsupported_reason": null,
                        "installed": true,
                        "version": "b13526",
                        "python_path": null,
                        "script_path": null,
                        "uv_path": null
                    },
                    "mlx_converter": {
                        "kind": "mlx_converter",
                        "supported": false,
                        "unsupported_reason": "Apple Silicon only",
                        "installed": false,
                        "version": null,
                        "python_path": null,
                        "script_path": null,
                        "uv_path": null
                    }
                }
            }
        });
        let (install, installed) = parse_install_state(&payload, CliConverterTool::Gguf).unwrap();
        assert!(install.active);
        assert_eq!(
            install.kind,
            Some(enif_runtime::ConverterToolKind::GgufConverter)
        );
        assert_eq!(install.downloaded, 50);
        assert_eq!(install.total, 100);
        assert!(installed);

        let (_, mlx_installed) = parse_install_state(&payload, CliConverterTool::Mlx).unwrap();
        assert!(!mlx_installed);
    }

    #[test]
    fn convert_url_appends_encoded_node_query_param() {
        let base = "http://127.0.0.1:1234";
        for path in [
            "/api/convert",
            "/api/convert/plan",
            "/api/convert/tools",
            "/api/convert/tools/install",
        ] {
            assert_eq!(convert_url(base, path, None), format!("{base}{path}"));
            assert_eq!(
                convert_url(base, path, Some("   ")),
                format!("{base}{path}")
            );
            assert_eq!(
                convert_url(base, path, Some(" gpu-node_1.local~2 ")),
                format!("{base}{path}?node=gpu-node_1.local~2")
            );
            assert_eq!(
                convert_url(base, path, Some("a&admin=1#frag?x=/%")),
                format!("{base}{path}?node=a%26admin%3D1%23frag%3Fx%3D%2F%25")
            );
        }
        assert_eq!(
            convert_url(base, "/api/convert", Some("mac studio")),
            "http://127.0.0.1:1234/api/convert?node=mac%20studio"
        );
    }

    #[test]
    fn attach_node_field_sets_trimmed_node_only_when_present() {
        let mut p = serde_json::json!({ "kind": "gguf_converter" });
        attach_node_field(&mut p, None);
        assert!(p.get("node").is_none());
        attach_node_field(&mut p, Some("  "));
        assert!(p.get("node").is_none());
        attach_node_field(&mut p, Some(" mac-worker "));
        assert_eq!(p["node"], "mac-worker");
    }
}
