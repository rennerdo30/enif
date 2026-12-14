use enif_core::{
    BackendPreference, KvCacheQuant, LoadPreset, LocalModel, MoeOffloadAction, MoePlan,
    SpeculativeMode, SplitMode, moe_layer_split, resolve_moe_plan,
};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct LaunchSpec {
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub moe_plan: Option<MoePlan>,
}

/// Abstraction over a local inference runtime backend so future engines can be swapped cleanly.
pub trait InferenceBackend: Send + Sync {
    fn kind(&self) -> BackendPreference;
    fn build_server_args(&self, model: &LocalModel, preset: &LoadPreset, port: u16) -> Vec<String>;
    fn build_launch_spec(
        &self,
        model: &LocalModel,
        preset: &LoadPreset,
        port: u16,
        available_vram_bytes: u64,
        available_ram_bytes: u64,
    ) -> LaunchSpec;
}

/// `llama-server` arguments for multi-token-prediction speculative decoding, if the preset asks
/// for it and the model has a draft file (`mtp-*.gguf`) or MTP heads inside the model.
pub fn speculative_args(model: &LocalModel, preset: &LoadPreset) -> Vec<String> {
    if preset.speculative == SpeculativeMode::Off {
        return Vec::new();
    }
    let mut args = Vec::new();
    if let Some(draft) = &model.draft_path {
        args.extend(["-md".to_string(), draft.to_string_lossy().to_string()]);
    } else if !model
        .metadata
        .as_ref()
        .and_then(|m| m.nextn_predict_layers)
        .is_some_and(|n| n > 0)
    {
        return Vec::new();
    }
    args.extend(["--spec-type".to_string(), "draft-mtp".to_string()]);
    if let Some(n) = preset.spec_draft_max {
        args.extend(["--spec-draft-n-max".to_string(), n.max(1).to_string()]);
    }
    args
}

#[derive(Debug, Clone)]
pub struct LlamaServerBackend {
    pub backend: BackendPreference,
    /// Free memory per discrete GPU, for layer splits across several GPUs.
    pub gpu_free_bytes: Vec<u64>,
}

impl LlamaServerBackend {
    pub fn new(backend: BackendPreference) -> Self {
        Self {
            backend,
            gpu_free_bytes: Vec::new(),
        }
    }

    pub fn with_gpus(mut self, gpu_free_bytes: Vec<u64>) -> Self {
        self.gpu_free_bytes = gpu_free_bytes;
        self
    }
}

impl InferenceBackend for LlamaServerBackend {
    fn kind(&self) -> BackendPreference {
        self.backend
    }

    fn build_server_args(&self, model: &LocalModel, preset: &LoadPreset, port: u16) -> Vec<String> {
        self.build_launch_spec(model, preset, port, 0, 0).args
    }

    fn build_launch_spec(
        &self,
        model: &LocalModel,
        preset: &LoadPreset,
        port: u16,
        available_vram_bytes: u64,
        available_ram_bytes: u64,
    ) -> LaunchSpec {
        let mut args = vec![
            "-m".to_string(),
            model.path.to_string_lossy().to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
            "--alias".to_string(),
            model.id.clone(),
            "-c".to_string(),
            preset.context_length.max(512).to_string(),
            "-b".to_string(),
            preset.batch_size.max(64).to_string(),
            "-ub".to_string(),
            preset.ubatch_size.max(32).to_string(),
            "--metrics".to_string(),
        ];

        // `-np` only when set: left alone, llama.cpp picks the slot count and shares one KV cache.
        // Speculative decoding runs with a single slot.
        let speculative = speculative_args(model, preset);
        if !speculative.is_empty() {
            args.extend(["-np".to_string(), "1".to_string()]);
            args.extend(speculative);
        } else if let Some(slots) = preset.parallel_slots {
            args.extend(["-np".to_string(), slots.max(1).to_string()]);
        }
        if preset.kv_unified {
            args.push("--kv-unified".to_string());
        }
        for (flag, value) in [
            ("--temp", preset.temperature.map(|v| v.to_string())),
            ("--top-p", preset.top_p.map(|v| v.to_string())),
            ("--top-k", preset.top_k.map(|v| v.to_string())),
            ("--min-p", preset.min_p.map(|v| v.to_string())),
            (
                "--presence-penalty",
                preset.presence_penalty.map(|v| v.to_string()),
            ),
            (
                "--repeat-penalty",
                preset.repeat_penalty.map(|v| v.to_string()),
            ),
        ] {
            if let Some(value) = value {
                args.extend([flag.to_string(), value]);
            }
        }

        let ngl = if self.backend == BackendPreference::Cpu {
            0
        } else {
            preset.gpu_layers.unwrap_or(999)
        };
        args.push("-ngl".to_string());
        args.push(ngl.to_string());

        if preset.flash_attention {
            args.push("-fa".to_string());
            args.push("on".to_string());
        } else {
            args.push("-fa".to_string());
            args.push("off".to_string());
        }

        if preset.kv_cache_k != KvCacheQuant::F16 {
            args.push("--cache-type-k".to_string());
            args.push(preset.kv_cache_k.cli_value().to_string());
        }
        if preset.kv_cache_v != KvCacheQuant::F16 {
            args.push("--cache-type-v".to_string());
            args.push(preset.kv_cache_v.cli_value().to_string());
        }

        if let Some(threads) = preset.threads
            && threads > 0
        {
            args.push("-t".to_string());
            args.push(threads.to_string());
        }

        if !preset.mmap {
            args.push("--no-mmap".to_string());
        }
        if preset.mlock {
            args.push("--mlock".to_string());
        }

        if let Some(rope) = preset.rope_scaling.cli_value() {
            args.push("--rope-scaling".to_string());
            args.push(rope.to_string());
        }
        if let Some(base) = preset.rope_freq_base {
            args.push("--rope-freq-base".to_string());
            args.push(base.to_string());
        }
        if let Some(scale) = preset.rope_freq_scale {
            args.push("--rope-freq-scale".to_string());
            args.push(scale.to_string());
        }

        args.push("--split-mode".to_string());
        args.push(preset.split_mode.cli_value().to_string());

        if preset.embeddings || model.is_embedding() {
            args.push("--embeddings".to_string());
        }

        if let Some(mmproj) = &model.mmproj_path {
            args.push("--mmproj".to_string());
            args.push(mmproj.to_string_lossy().to_string());
        }

        let plan = resolve_moe_plan(
            model.total_bytes,
            model.metadata.as_ref(),
            preset,
            available_vram_bytes,
            available_ram_bytes,
            self.backend,
        );
        let explicit_split = preset
            .tensor_split
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let split = explicit_split.or_else(|| match plan.action {
            MoeOffloadAction::FirstNLayers(n) if preset.split_mode == SplitMode::Layer => {
                moe_layer_split(model.metadata.as_ref(), n, &self.gpu_free_bytes).map(|counts| {
                    counts
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                })
            }
            _ => None,
        });
        if let Some(ts) = split {
            args.push("--tensor-split".to_string());
            args.push(ts);
        }

        let mut env = Vec::new();
        match plan.action {
            MoeOffloadAction::None => {}
            MoeOffloadAction::AllCpu => {
                args.push("-cmoe".to_string());
            }
            MoeOffloadAction::FirstNLayers(n) => {
                args.push("-ncmoe".to_string());
                args.push(n.to_string());
            }
        }
        if plan.action.is_offloading() && plan.cache_mib > 0 {
            args.push("--moe-cache-mib".to_string());
            args.push(plan.cache_mib.to_string());
            if plan.cpu_share > 0.001 {
                args.push("--moe-cache-cpu-share".to_string());
                args.push(format!("{:.2}", plan.cpu_share));
            }
        }
        if let Some(dio_val) = plan.direct_io.env_value() {
            env.push(("LLAMA_MOE_CACHE_DIRECT_IO".to_string(), dio_val.to_string()));
        }

        for extra in &preset.extra_args {
            if !extra.trim().is_empty() {
                args.push(extra.clone());
            }
        }

        let moe_plan = (plan.is_moe || plan.action.is_offloading()).then_some(plan);
        LaunchSpec {
            args,
            env,
            moe_plan,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn builds_complete_llama_server_cli_args() {
        let model = LocalModel {
            id: "demo/model-Q4_K_M".into(),
            display_name: "Demo".into(),
            path: PathBuf::from("models/demo.gguf"),
            shard_paths: vec![PathBuf::from("models/demo.gguf")],
            total_bytes: 4_000_000_000,
            modified_at: None,
            quant: Some("Q4_K_M".into()),
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: None,
        };
        let preset = LoadPreset {
            gpu_layers: Some(33),
            context_length: 16384,
            kv_cache_k: KvCacheQuant::Q8_0,
            kv_cache_v: KvCacheQuant::Q8_0,
            mmap: false,
            ..Default::default()
        };

        let backend = LlamaServerBackend::new(BackendPreference::Vulkan);
        let args = backend.build_server_args(&model, &preset, 49152);
        assert!(args.windows(2).any(|w| w == ["-ngl", "33"]));
        assert!(args.windows(2).any(|w| w == ["-c", "16384"]));
        assert!(args.windows(2).any(|w| w == ["--cache-type-k", "q8_0"]));
        assert!(args.contains(&"--no-mmap".to_string()));
        assert!(!args.contains(&"-cmoe".to_string()));
    }

    #[test]
    fn auto_wires_moe_offload_and_cache_for_oversized_moe() {
        use enif_core::{GgufMetadata, MoeDirectIoMode, MoeOffloadMode};

        let gib = 1024 * 1024 * 1024u64;
        let model = LocalModel {
            id: "unsloth/Qwen4-35B-A3B-UD-IQ1_S".into(),
            display_name: "Qwen4-35B-A3B".into(),
            path: PathBuf::from("models/qwen4.gguf"),
            shard_paths: vec![PathBuf::from("models/qwen4.gguf")],
            total_bytes: 20 * gib,
            modified_at: None,
            quant: Some("IQ1_S".into()),
            metadata: Some(GgufMetadata {
                version: 3,
                tensor_count: 911,
                kv_count: 70,
                architecture: Some("qwen4exp".into()),
                name: Some("Qwen4-35B-A3B".into()),
                author: None,
                file_type: Some(24),
                quant_label: Some("IQ1_S".into()),
                block_count: Some(41),
                context_length: Some(1_048_576),
                embedding_length: Some(2048),
                attention_head_count: Some(16),
                attention_head_count_kv: Some(2),
                feed_forward_length: None,
                attention_key_length: Some(256),
                attention_value_length: Some(256),
                expert_count: Some(256),
                expert_used_count: Some(8),
                expert_feed_forward_length: Some(512),
                expert_shared_feed_forward_length: Some(512),
                leading_dense_block_count: None,
                vocab_size: Some(248_000),
                parameter_count: Some(35_000_000_000),
                is_embedding_model: false,
                supports_vision: false,
                has_chat_template: true,
                split_count: Some(2),
                split_index: Some(0),
                full_attention_interval: None,
                kv_heads_per_layer: None,
                sliding_window: None,
                sliding_window_pattern: None,
                kv_lora_rank: None,
                rope_dimension_count: None,
                nextn_predict_layers: None,
                tensor_summary: None,
                tensors: Vec::new(),
            }),
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: None,
        };

        let backend = LlamaServerBackend::new(BackendPreference::Vulkan);
        let auto_spec =
            backend.build_launch_spec(&model, &LoadPreset::default(), 49152, 16 * gib, 48 * gib);
        assert!(auto_spec.args.contains(&"-ncmoe".to_string()));
        assert!(!auto_spec.args.contains(&"--moe-cache-mib".to_string()));
        assert!(auto_spec.env.is_empty());

        // When host experts exceed RAM (NVMe streaming), auto switches to `-cmoe` + conservative VRAM cache.
        let nvme_spec =
            backend.build_launch_spec(&model, &LoadPreset::default(), 49152, 16 * gib, 12 * gib);
        assert!(nvme_spec.args.contains(&"-cmoe".to_string()));
        assert!(nvme_spec.args.contains(&"--moe-cache-mib".to_string()));

        let explicit = LoadPreset {
            moe_offload: MoeOffloadMode::FirstNLayers,
            moe_cpu_layers: Some(24),
            moe_cache_mib: Some(4096),
            moe_cache_cpu_share: Some(0.25),
            moe_direct_io: MoeDirectIoMode::ForceOn,
            ..Default::default()
        };
        let explicit_spec = backend.build_launch_spec(&model, &explicit, 49152, 16 * gib, 48 * gib);
        assert!(explicit_spec.args.windows(2).any(|w| w == ["-ncmoe", "24"]));
        assert!(
            explicit_spec
                .args
                .windows(2)
                .any(|w| w == ["--moe-cache-mib", "4096"])
        );
        assert!(
            explicit_spec
                .args
                .windows(2)
                .any(|w| w == ["--moe-cache-cpu-share", "0.25"])
        );
        assert!(
            explicit_spec
                .env
                .contains(&("LLAMA_MOE_CACHE_DIRECT_IO".to_string(), "1".to_string()))
        );
    }
}
