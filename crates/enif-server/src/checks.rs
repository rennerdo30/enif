//! Low-priority loopback inference, outside routing, logs and billing.
use crate::Controller;
use enif_runtime::Lease;
use reqwest::{Client, multipart};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};
use tokio::time::sleep;

pub fn silent_wav() -> Vec<u8> {
    let mut bytes = vec![0u8; 32044];
    bytes[..4].copy_from_slice(b"RIFF");
    bytes[8..16].copy_from_slice(b"WAVEfmt ");
    bytes[36..40].copy_from_slice(b"data");
    for (i, n) in [
        (4, 32036u32),
        (16, 16),
        (24, 16000),
        (28, 32000),
        (40, 32000),
    ] {
        bytes[i..i + 4].copy_from_slice(&n.to_le_bytes());
    }
    for (i, n) in [(20, 1u16), (22, 1), (32, 2), (34, 16)] {
        bytes[i..i + 2].copy_from_slice(&n.to_le_bytes());
    }
    bytes
}

fn valid(task: &str, v: &Value) -> bool {
    if v.get("error").is_some_and(|e| !e.is_null()) {
        return false;
    }
    match task {
        "audio" => v["text"].is_string(),
        "images" => v["data"][0]["b64_json"]
            .as_str()
            .is_some_and(|b| !b.is_empty()),
        "embeddings" => v["data"][0]["embedding"][0].is_number(),
        "rerank" => v["results"][0]["relevance_score"].is_number(),
        _ => {
            v["choices"][0]["text"].is_string() || v["choices"][0]["message"]["content"].is_string()
        }
    }
}

/// A speech check passes with a WAV file that holds some audio.
fn valid_speech(data: &[u8]) -> bool {
    crate::speech::wav_seconds(data).is_some_and(|s| s > 0.0)
}

fn completions_check_body(model: &str, engine: Option<enif_core::ModelEngine>) -> Value {
    let wire_model = if engine == Some(enif_core::ModelEngine::Mlx) {
        crate::forward::MLX_WIRE_MODEL
    } else {
        model
    };
    json!({"model": wire_model, "prompt": "Hello", "max_tokens": 1, "stream": false})
}

async fn check(
    client: &Client,
    lease: &Lease,
    engine: Option<enif_core::ModelEngine>,
) -> Result<(), (&'static str, bool)> {
    let base = lease.upstream_base_url();
    let model = lease.model_id();
    let task = lease.task();
    let request=match task {
        "audio"=>client.post(format!("{base}/inference")).multipart(multipart::Form::new().text("response_format","json").part("file",multipart::Part::bytes(silent_wav()).file_name("silence.wav"))),
        "speech"=>client.post(format!("{base}/tts")).json(&json!({"input":"Hello."})),
        "images"=>client.post(format!("{base}/v1/images/generations")).json(&json!({"model":model,"prompt":"white square","size":"256x256","n":1,"steps":1,"response_format":"b64_json"})),
        "embeddings"=>client.post(format!("{base}/v1/embeddings")).json(&json!({"model":model,"input":"test"})),
        "rerank"=>client.post(format!("{base}/v1/rerank")).json(&json!({"model":model,"query":"test","documents":["test"]})),
        _=>client.post(format!("{base}/v1/completions")).json(&completions_check_body(model, engine)),
    };
    let mut response = request.send().await.map_err(|e| {
        (
            if e.is_timeout() {
                "Timed out"
            } else {
                "Unreachable"
            },
            false,
        )
    })?;
    let mut data = vec![];
    while let Some(part) = response.chunk().await.map_err(|_| ("Interrupted", false))? {
        if data.len() + part.len() > 4 * 1024 * 1024 {
            return Err(("Response too large", false));
        }
        data.extend_from_slice(&part);
    }
    if !response.status().is_success() {
        let oom = String::from_utf8_lossy(&data)
            .to_ascii_lowercase()
            .contains("out of memory");
        return Err((if oom { "Out of memory" } else { "Rejected" }, oom));
    }
    if task == "speech" {
        return if valid_speech(&data) {
            Ok(())
        } else {
            Err(("Invalid output", false))
        };
    }
    if !serde_json::from_slice(&data).is_ok_and(|v| valid(task, &v)) {
        return Err(("Invalid output", false));
    }
    Ok(())
}

async fn probe(client: &Client, lease: Lease, engine: Option<enif_core::ModelEngine>) {
    let start = Instant::now();
    let result = check(client, &lease, engine);
    tokio::pin!(result);
    loop {
        tokio::select! {
            response=&mut result=>{
                match response{
                    Ok(())=>lease.report_probe(&format!("Passed in {} ms",start.elapsed().as_millis()),false),
                    Err((reason,oom))=>lease.report_probe(reason,oom)
                }
                return;
            }
            _=sleep(Duration::from_millis(100))=>if lease.interrupted(){return;}
        }
    }
}

pub(crate) async fn run(controller: Controller) {
    let Ok(client) = Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(45))
        .build()
    else {
        return;
    };
    let state = controller.state();
    let scheduler = &state.scheduler;
    let mut checked = HashMap::<String, Instant>::new();
    let mut pending: Option<String> = None;
    let started = Instant::now();
    while !scheduler.closed() {
        sleep(Duration::from_secs(5)).await;
        let cfg = controller.config().await;
        if !controller.gateway_status().running
            || controller
                .tuner()
                .status()
                .is_some_and(|t| t.phase == crate::tuner::TunePhase::Running)
            || scheduler.closed()
        {
            scheduler.release_checks();
            continue;
        }
        let hw = state.hardware.read().await.clone();
        let models = state.models.read().await.clone();
        let snapshot = scheduler.snapshot();
        if let Some(id) = &pending {
            if snapshot
                .models
                .iter()
                .any(|m| m.model_id == *id && m.phase == enif_runtime::ModelPhase::Loading)
            {
                continue;
            }
            if cfg.server.automatic_health_checks
                && let Some(lease) = scheduler.probe(id)
            {
                let engine = state
                    .runtime
                    .get_slot(lease.model_id())
                    .await
                    .map(|s| s.engine);
                probe(&client, lease, engine).await;
            }
            scheduler.release_checks();
            pending = None;
            continue;
        }
        if cfg.server.predictive_loading
            && cfg.server.jit_load
            && let Some(id) = scheduler.predicted(&models)
            && let Some(model) = models.iter().find(|m| m.id == id)
            && scheduler.spare_load(model, &cfg, &hw, false)
        {
            continue;
        }
        if !cfg.server.automatic_health_checks || started.elapsed() < Duration::from_secs(60) {
            continue;
        }
        checked.retain(|_, t| t.elapsed() < Duration::from_secs(1800));
        let mut resident = std::collections::HashSet::new();
        let mut ran = false;
        for m in &snapshot.models {
            if let Some(model) = models.iter().find(|model| model.id == m.model_id) {
                resident.insert(model.engine.short_name());
            }
            if !checked.contains_key(&m.model_id)
                && let Some(lease) = scheduler.probe(&m.model_id)
            {
                let engine = state
                    .runtime
                    .get_slot(lease.model_id())
                    .await
                    .map(|s| s.engine);
                checked.insert(m.model_id.clone(), Instant::now());
                probe(&client, lease, engine).await;
                ran = true;
                break;
            }
        }
        if ran || !cfg.server.jit_load || !snapshot.queue.is_empty() {
            continue;
        }
        // One small representative per otherwise absent engine, never an entire library.
        for engine in enif_core::ModelEngine::ALL {
            if resident.contains(engine.short_name()) {
                continue;
            }
            if let Some(model) = models
                .iter()
                .filter(|m| m.engine == engine)
                .min_by_key(|m| m.total_bytes)
                && !checked.contains_key(&model.id)
                && scheduler.spare_load(model, &cfg, &hw, true)
            {
                checked.insert(model.id.clone(), Instant::now());
                pending = Some(model.id.clone());
                break;
            }
        }
    }
}

#[test]
fn checks_validate_task_specific_inference() {
    for (task, v) in [
        ("audio", json!({"text":""})),
        ("images", json!({"data":[{"b64_json":"aGVsbG8="}]})),
        ("embeddings", json!({"data":[{"embedding":[0.2]}]})),
        ("rerank", json!({"results":[{"relevance_score":0.5}]})),
        ("chat", json!({"choices":[{"text":"Hi"}]})),
    ] {
        assert!(valid(task, &v));
        assert!(!valid(task, &json!({"status":"ok"})));
        assert!(!valid(task, &json!({"error":"out of memory"})));
    }
    assert!(valid_speech(&silent_wav()));
    assert!(!valid_speech(
        br#"{"error":"this server does not support audio generation"}"#
    ));
}

#[test]
fn mlx_health_check_uses_default_model() {
    let mlx = completions_check_body(
        "mlx-community/Qwen3-8B-4bit",
        Some(enif_core::ModelEngine::Mlx),
    );
    assert_eq!(mlx["model"], "default_model");
    let llama = completions_check_body("demo/model-Q4", Some(enif_core::ModelEngine::LlamaCpp));
    assert_eq!(llama["model"], "demo/model-Q4");
    let unknown = completions_check_body("demo/model", None);
    assert_eq!(unknown["model"], "demo/model");
}
