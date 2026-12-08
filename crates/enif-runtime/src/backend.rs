use enif_core::{BackendPreference, KvCacheQuant, LoadPreset, LocalModel};

/// Abstraction over a local inference runtime backend so future engines can be swapped cleanly.
pub trait InferenceBackend: Send + Sync {
    fn kind(&self) -> BackendPreference;
    fn build_server_args(&self, model: &LocalModel, preset: &LoadPreset, port: u16) -> Vec<String>;
}

#[derive(Debug, Clone)]
pub struct LlamaServerBackend {
    pub backend: BackendPreference,
}

impl LlamaServerBackend {
    pub fn new(backend: BackendPreference) -> Self {
        Self { backend }
    }
}

impl InferenceBackend for LlamaServerBackend {
    fn kind(&self) -> BackendPreference {
        self.backend
    }

    fn build_server_args(&self, model: &LocalModel, preset: &LoadPreset, port: u16) -> Vec<String> {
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
            "-np".to_string(),
            preset.parallel_slots.max(1).to_string(),
            "--metrics".to_string(),
        ];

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

        if let Some(ts) = preset
            .tensor_split
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            args.push("--tensor-split".to_string());
            args.push(ts.to_string());
        }

        if preset.embeddings || model.is_embedding() {
            args.push("--embeddings".to_string());
        }

        if let Some(mmproj) = &model.mmproj_path {
            args.push("--mmproj".to_string());
            args.push(mmproj.to_string_lossy().to_string());
        }

        for extra in &preset.extra_args {
            if !extra.trim().is_empty() {
                args.push(extra.clone());
            }
        }

        args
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
    }
}
