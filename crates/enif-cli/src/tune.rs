//! `enif tune`: runs auto-tune on the server, follows it live and applies a result.

use std::error::Error;
use std::time::Duration;

use chrono::{DateTime, Utc};
use enif_core::{KvCacheQuant, ModelEngine, MoeDirectIoMode, MoeOffloadAction, SpeculativeMode};
use enif_server::tuner::{TunePhase, TuneStatus, TuneStop, TuneTrial};

use crate::unauthorized_hint;

const POLL_INTERVAL: Duration = Duration::from_secs(2);
/// Speed changes smaller than this (as a fraction) are not shown.
const SAME_SPEED: f64 = 0.02;
/// Speeds at or above this are printed without decimals.
const WHOLE_NUMBER_SPEED: f64 = 100.0;
const PERCENT: f64 = 100.0;

type CliResult<T> = Result<T, Box<dyn Error>>;

/// What `enif tune` was asked to do.
pub struct TuneArgs {
    pub model: Option<String>,
    pub status: bool,
    pub stop: bool,
    pub apply: Option<String>,
}

pub async fn run(http: &reqwest::Client, server: &str, args: TuneArgs) -> CliResult<()> {
    if args.stop {
        send(http.delete(format!("{server}/api/tune")), "Stop").await?;
        println!("Stopping auto-tune; the model is put back as it was.");
        // Return once that is done, so that a new run can start right away.
        let mut stopping = None;
        while let Some(status) = fetch(http, server).await? {
            if *stopping.get_or_insert(status.started_at) != status.started_at {
                break; // Somebody else has started the next run already.
            }
            if status.phase != TunePhase::Running {
                if let Some(error) = &status.restore_error {
                    println!("Note: {error}");
                }
                break;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
        return Ok(());
    }
    if args.status {
        match fetch(http, server).await? {
            Some(status) => print_report(&status),
            None => println!("No auto-tune run since the server started."),
        }
        return Ok(());
    }
    let Some(model) = args.model else {
        let choice = args
            .apply
            .ok_or("Name a model to tune, or pass --status, --stop or --apply <choice>")?;
        let status = fetch(http, server)
            .await?
            .ok_or("No auto-tune run to apply a result from")?;
        return apply(http, server, &status, &choice).await;
    };

    let started: TuneStatus = send(
        http.post(format!("{server}/api/tune"))
            .json(&serde_json::json!({ "model_id": model })),
        "Auto-tune",
    )
    .await?
    .json()
    .await?;
    println!(
        "Auto-tuning {} with about {} settings. This takes a few minutes; it stops if other requests arrive.",
        started.model_id, started.planned
    );
    println!("Press Ctrl+C to stop.\n");

    let status = follow(http, server, started.started_at).await?;
    println!();
    print_summary(&status);
    match (&args.apply, status.phase) {
        (Some(choice), TunePhase::Done) => apply(http, server, &status, choice).await,
        (_, TunePhase::Done) => {
            println!(
                "\nSave one as the model's preset with: enif tune --apply best   (or replies, prompts, or a result number)"
            );
            Ok(())
        }
        (_, TunePhase::Failed) => Err(status
            .error
            .unwrap_or_else(|| "No setting could be measured".into())
            .into()),
        _ => Ok(()),
    }
}

/// `status` if it belongs to the run started at `started_at`. The server only keeps the latest
/// run, so results of another one must not be shown or applied as this one's.
fn same_run(status: Option<TuneStatus>, started_at: DateTime<Utc>) -> CliResult<TuneStatus> {
    let status = status.ok_or("The auto-tune run disappeared (did the server restart?)")?;
    if status.started_at != started_at {
        return Err(
            "This run has ended and another one was started since. See it with: enif tune --status"
                .into(),
        );
    }
    Ok(status)
}

/// Prints each trial as it finishes until the run ends; Ctrl+C stops the run.
async fn follow(
    http: &reqwest::Client,
    server: &str,
    started_at: DateTime<Utc>,
) -> CliResult<TuneStatus> {
    let mut printed = 0;
    let mut stop_sent = false;
    loop {
        tokio::select! {
            () = tokio::time::sleep(POLL_INTERVAL) => {}
            _ = tokio::signal::ctrl_c() => {
                if !stop_sent {
                    println!("Stopping… (press Ctrl+C again to exit immediately)");
                    send(http.delete(format!("{server}/api/tune")), "Stop").await?;
                    stop_sent = true;
                } else {
                    println!("Exiting while the server finishes stopping.");
                    return same_run(fetch(http, server).await?, started_at);
                }
            }
        }
        let status = same_run(fetch(http, server).await?, started_at)?;
        let reference = reference(&status);
        while let Some(trial) = status.trials.get(printed).filter(|t| !t.running) {
            println!(
                "{}",
                trial_line(
                    printed,
                    status.planned,
                    trial,
                    status.engine,
                    reference,
                    None
                )
            );
            printed += 1;
        }
        if status.phase != TunePhase::Running {
            return Ok(status);
        }
    }
}

/// The trial speeds are compared with: the saved preset, else the first that worked.
fn reference(status: &TuneStatus) -> Option<&TuneTrial> {
    status
        .trials
        .iter()
        .find(|t| t.baseline && t.prefill_tps.is_some())
        .or_else(|| status.trials.iter().find(|t| t.prefill_tps.is_some()))
}

fn speed(value: f64) -> String {
    if value >= WHOLE_NUMBER_SPEED {
        format!("{value:.0}")
    } else {
        format!("{value:.1}")
    }
}

fn change(value: f64, reference: Option<f64>) -> String {
    match reference {
        Some(r) if r > 0.0 && (value / r - 1.0).abs() >= SAME_SPEED => {
            format!(" ({:+.0}%)", (value / r - 1.0) * PERCENT)
        }
        _ => String::new(),
    }
}

fn describe(trial: &TuneTrial, engine: ModelEngine) -> String {
    if engine == ModelEngine::Mlx {
        return match trial.preset.mlx_kv_bits {
            None => "MLX KV f16 (auto)".into(),
            Some(bits) => format!("MLX KV {bits}-bit"),
        };
    }
    let mut parts = vec![format!("micro-batch {}", trial.preset.ubatch_size)];
    if !trial.preset.flash_attention {
        parts.push("FA off".into());
    }
    if trial.preset.kv_cache_k != KvCacheQuant::F16 || trial.preset.kv_cache_v != KvCacheQuant::F16
    {
        if trial.preset.kv_cache_k == trial.preset.kv_cache_v {
            parts.push(format!("KV {}", trial.preset.kv_cache_k.cli_value()));
        } else {
            parts.push(format!(
                "KV {}/{}",
                trial.preset.kv_cache_k.cli_value(),
                trial.preset.kv_cache_v.cli_value()
            ));
        }
    }
    match trial.moe_action {
        Some(MoeOffloadAction::None) => parts.push("all experts on GPU".into()),
        Some(MoeOffloadAction::AllCpu) => parts.push("all experts in RAM".into()),
        Some(MoeOffloadAction::FirstNLayers(n)) => {
            parts.push(format!("experts of {n} layers in RAM"));
        }
        None => {}
    }
    match trial.moe_cache_mib {
        Some(0) => parts.push("expert cache off".into()),
        Some(mib) => parts.push(format!("expert cache {mib} MiB")),
        None => {}
    }
    if let Some(mib) = trial.moe_pin_mib.filter(|&m| m > 0) {
        parts.push(format!("hot-expert pin {mib} MiB"));
    }
    match trial.preset.moe_direct_io {
        MoeDirectIoMode::ForceOn => parts.push("DirectIO on".into()),
        MoeDirectIoMode::ForceOff => parts.push("DirectIO off".into()),
        MoeDirectIoMode::Auto => {}
    }
    if trial.preset.speculative == SpeculativeMode::Mtp {
        parts.push("MTP on".into());
    }
    parts.join(", ")
}

fn trial_line(
    index: usize,
    total: usize,
    trial: &TuneTrial,
    engine: ModelEngine,
    reference: Option<&TuneTrial>,
    label: Option<&str>,
) -> String {
    let compare = reference.filter(|r| !std::ptr::eq(*r, trial));
    let result = match (trial.prefill_tps, trial.decode_tps, &trial.error) {
        (Some(pp), Some(tg), _) => format!(
            "prompts {} tok/s{}, replies {} tok/s{}",
            speed(pp),
            change(pp, compare.and_then(|r| r.prefill_tps)),
            speed(tg),
            change(tg, compare.and_then(|r| r.decode_tps)),
        ),
        (_, _, Some(err)) => format!("failed: {err}"),
        _ => "not measured".into(),
    };
    let mut tags = Vec::new();
    if trial.baseline {
        tags.push("current preset");
    }
    if let Some(label) = label {
        tags.push(label);
    }
    let tags = if tags.is_empty() {
        String::new()
    } else {
        format!("  [{}]", tags.join(", "))
    };
    format!(
        "[{}/{}] {}: {}{}",
        index + 1,
        total.max(index + 1),
        describe(trial, engine),
        result,
        tags
    )
}

fn label_for(status: &TuneStatus, index: usize) -> Option<&'static str> {
    if status.best_balanced == Some(index) {
        Some("best overall")
    } else if status.best_replies == Some(index) {
        Some("fastest replies")
    } else if status.best_long_prompts == Some(index) {
        Some("fastest prompts")
    } else {
        None
    }
}

fn print_summary(status: &TuneStatus) {
    match status.phase {
        TunePhase::Done => {
            let pick = |name: &str, index: Option<usize>| {
                if let Some(trial) = index.and_then(|i| status.trials.get(i)) {
                    println!(
                        "{name:<16} #{}  {}",
                        index.unwrap_or_default() + 1,
                        describe(trial, status.engine)
                    );
                }
            };
            pick("Best overall:", status.best_balanced);
            pick("Fastest replies:", status.best_replies);
            pick("Fastest prompts:", status.best_long_prompts);
        }
        TunePhase::Stopped => match status.stop_reason {
            Some(TuneStop::OtherRequests) => println!("Stopped because other requests arrived."),
            _ => println!("Stopped."),
        },
        TunePhase::Failed => println!("No setting could be measured."),
        TunePhase::Running => {}
    }
    if let Some(error) = &status.restore_error {
        println!("Note: {error}");
    }
}

fn print_report(status: &TuneStatus) {
    let state = match status.phase {
        TunePhase::Running => "running",
        TunePhase::Done => "finished",
        TunePhase::Stopped => "stopped",
        TunePhase::Failed => "failed",
    };
    println!("Auto-tune of {} ({state})", status.model_id);
    let reference = reference(status);
    for (i, trial) in status.trials.iter().enumerate() {
        if trial.running {
            println!(
                "[{}/{}] {}: measuring…",
                i + 1,
                status.planned,
                describe(trial, status.engine)
            );
        } else {
            println!(
                "{}",
                trial_line(
                    i,
                    status.planned,
                    trial,
                    status.engine,
                    reference,
                    label_for(status, i)
                )
            );
        }
    }
    if status.phase != TunePhase::Running {
        println!();
        print_summary(status);
    }
}

/// Resolves `best`, `replies`, `prompts` or a 1-based result number to a trial index.
fn resolve_choice(status: &TuneStatus, choice: &str) -> CliResult<usize> {
    let index = match choice.trim().to_ascii_lowercase().as_str() {
        "best" | "overall" => status.best_balanced,
        "replies" => status.best_replies,
        "prompts" => status.best_long_prompts,
        n => n
            .parse::<usize>()
            .ok()
            .and_then(|n| n.checked_sub(1))
            .filter(|i| *i < status.trials.len()),
    };
    index.ok_or_else(|| {
        format!("'{choice}' is not a result here: use best, replies, prompts or a result number")
            .into()
    })
}

async fn apply(
    http: &reqwest::Client,
    server: &str,
    status: &TuneStatus,
    choice: &str,
) -> CliResult<()> {
    let index = resolve_choice(status, choice)?;
    send(
        http.post(format!("{server}/api/tune/apply"))
            .json(&serde_json::json!({ "index": index })),
        "Apply",
    )
    .await?;
    if let Some(trial) = status.trials.get(index) {
        println!(
            "Saved result #{} as the preset of {}: {}. It takes effect the next time the model loads.",
            index + 1,
            status.model_id,
            describe(trial, status.engine)
        );
    }
    Ok(())
}

async fn fetch(http: &reqwest::Client, server: &str) -> CliResult<Option<TuneStatus>> {
    Ok(send(http.get(format!("{server}/api/tune")), "Status")
        .await?
        .json()
        .await?)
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
    use enif_core::LoadPreset;

    fn trial(ub: u32, pp: Option<f64>, tg: Option<f64>) -> TuneTrial {
        TuneTrial {
            preset: LoadPreset {
                ubatch_size: ub,
                ..Default::default()
            },
            baseline: ub == 512,
            running: false,
            moe_action: Some(MoeOffloadAction::FirstNLayers(12)),
            moe_cache_mib: Some(0),
            moe_pin_mib: None,
            prefill_tps: pp,
            decode_tps: tg,
            prompt_tokens: None,
            error: None,
            host_expert_mib: None,
        }
    }

    fn status() -> TuneStatus {
        TuneStatus {
            model_id: "m".into(),
            engine: ModelEngine::LlamaCpp,
            phase: TunePhase::Done,
            stop_reason: None,
            error: None,
            restore_error: None,
            started_at: Utc::now(),
            finished_at: None,
            planned: 2,
            trials: vec![
                trial(512, Some(1000.0), Some(20.0)),
                trial(2048, Some(1500.0), Some(19.9)),
            ],
            best_balanced: Some(1),
            best_replies: Some(0),
            best_long_prompts: Some(1),
        }
    }

    #[test]
    fn results_of_another_run_are_not_taken_for_this_one() {
        let ours = status();
        let started_at = ours.started_at;
        // The time must survive the trip through the API.
        let json = serde_json::to_string(&ours).unwrap();
        let received: TuneStatus = serde_json::from_str(&json).unwrap();
        assert!(same_run(Some(received), started_at).is_ok());

        let mut next = status();
        next.started_at = started_at + chrono::TimeDelta::seconds(1);
        assert!(same_run(Some(next), started_at).is_err());
        assert!(same_run(None, started_at).is_err());
    }

    #[test]
    fn choices_map_to_results() {
        let s = status();
        assert_eq!(resolve_choice(&s, "best").unwrap(), 1);
        assert_eq!(resolve_choice(&s, "replies").unwrap(), 0);
        assert_eq!(resolve_choice(&s, "2").unwrap(), 1);
        assert!(resolve_choice(&s, "0").is_err());
        assert!(resolve_choice(&s, "3").is_err());
        assert!(resolve_choice(&s, "fastest").is_err());
    }

    #[test]
    fn lines_show_settings_and_changes_against_the_saved_preset() {
        let s = status();
        let reference = reference(&s);
        let line = trial_line(
            1,
            2,
            &s.trials[1],
            ModelEngine::LlamaCpp,
            reference,
            Some("best overall"),
        );
        assert_eq!(
            line,
            "[2/2] micro-batch 2048, experts of 12 layers in RAM, expert cache off: prompts 1500 tok/s (+50%), replies 19.9 tok/s  [best overall]"
        );
        let base = trial_line(0, 2, &s.trials[0], ModelEngine::LlamaCpp, reference, None);
        assert!(
            base.ends_with("replies 20.0 tok/s  [current preset]"),
            "{base}"
        );
    }

    #[test]
    fn describe_includes_fa_kv_direct_io_mtp_and_mlx() {
        let mut t = trial(2048, Some(1000.0), Some(25.0));
        t.preset.flash_attention = false;
        t.preset.kv_cache_k = KvCacheQuant::Q8_0;
        t.preset.kv_cache_v = KvCacheQuant::Q8_0;
        t.preset.moe_direct_io = MoeDirectIoMode::ForceOn;
        t.preset.speculative = SpeculativeMode::Mtp;
        let desc = describe(&t, ModelEngine::LlamaCpp);
        assert!(desc.contains("FA off"), "{desc}");
        assert!(desc.contains("KV q8_0"), "{desc}");
        assert!(desc.contains("DirectIO on"), "{desc}");
        assert!(desc.contains("MTP on"), "{desc}");

        let mut mlx_t = trial(512, Some(900.0), Some(40.0));
        assert_eq!(describe(&mlx_t, ModelEngine::Mlx), "MLX KV f16 (auto)");
        mlx_t.preset.mlx_kv_bits = Some(4);
        assert_eq!(describe(&mlx_t, ModelEngine::Mlx), "MLX KV 4-bit");
    }
}
