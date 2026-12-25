//! Headless offscreen screenshot harness using `egui_kittest` (wgpu).
//!
//! Renders every screen of `EnifApp` (including the Windows 11 custom titlebar caption buttons
//! and the first-run runtime auto-install onboarding banner) to PNG files for visual review.
//!
//! Run:
//! `ENIF_SCREENSHOT_DIR=./screenshots cargo test -p enif-gui --features screenshots render_all_screenshots -- --ignored --nocapture`

use std::collections::HashMap;
use std::path::PathBuf;

use chrono::{Duration, Utc};
use eframe::egui::vec2;
use egui_kittest::Harness;
use enif_core::{
    AppConfig, BackendPreference, ConversionKind, GgufMetadata, KvCacheQuant, LoadPreset,
    LocalModel, ModelEngine, QuantPlanEstimate, QuantRecipe, SafetensorsOutType, SdModelComponents,
    VramFitLevel,
};
use enif_hf::{
    DownloadStatus, DownloadTaskInfo, HfFilePart, HfGgufOption, HfGgufOptionSummary,
    HfRepoSearchResult, HfRepoSummary, HfSearchDirection, HfSearchFormat, HfSearchSort,
};
use enif_hw::{GpuInfo, GpuVendor, HardwareSnapshot};
use enif_runtime::{
    ConverterInstallStatus, ConverterToolKind, ConverterToolStatus, ConverterToolsStatus,
    LoadedSlotInfo, RuntimeBinary, RuntimeSource, SlotStatus,
};
use enif_server::RequestLogEntry;
use enif_server::converter::{ConvertJobStatus, ConvertPhase};
use uuid::Uuid;

use crate::app::{EnifApp, ModelsSubTab, NavTab, PlaygroundMessage, SnippetLang};
use crate::theme::{apply_palette, install_theme};

const GIB: u64 = 1024 * 1024 * 1024;

fn fixture_app(nav: NavTab, models_subtab: ModelsSubTab, runtime_installed: bool) -> EnifApp {
    let mut config = AppConfig {
        models_dir: PathBuf::from("models"),
        runtime_dir: PathBuf::from("runtime"),
        backend_preference: BackendPreference::Auto,
        ..AppConfig::default()
    };
    config.server.host = "127.0.0.1".into();
    config.server.port = 1234;
    config.server.cors_enabled = true;
    config.server.jit_load = true;
    config.server.idle_ttl_secs = 1800;

    let hw = HardwareSnapshot {
        os: "windows".into(),
        arch: "x86_64".into(),
        cpu_brand: "AMD Ryzen 9 9950X3D2 16-Core Processor".into(),
        cpu_physical_cores: 16,
        cpu_logical_cores: 32,
        cpu_usage_percent: 14.0,
        cpu_details: enif_hw::CpuDetails {
            vendor: Some("AMD".into()),
            frequency_mhz: Some(4300),
            base_frequency_mhz: Some(4300),
            max_frequency_mhz: Some(5700),
            sockets: Some(1),
            numa_nodes: Some(1),
            l2_cache_bytes: Some(16 * 1024 * 1024),
            l3_cache_bytes: Some(128 * 1024 * 1024),
            features: vec!["AVX2".into(), "FMA".into(), "F16C".into(), "AVX-512".into()],
            ..Default::default()
        },
        ram_total_bytes: 64 * GIB,
        ram_used_bytes: 21 * GIB,
        ram_available_bytes: 43 * GIB,
        gpus: vec![
            GpuInfo {
                index: 0,
                name: "AMD Radeon RX 9070 XT".into(),
                vendor: GpuVendor::Amd,
                vram_total_bytes: 16 * GIB,
                vram_used_bytes: if runtime_installed {
                    10 * GIB + 300 * 1024 * 1024
                } else {
                    180 * 1024 * 1024
                },
                vram_free_bytes: if runtime_installed {
                    5 * GIB + 724 * 1024 * 1024
                } else {
                    15 * GIB + 844 * 1024 * 1024
                },
                vram_budget_bytes: 16 * GIB,
                is_integrated: false,
                is_unified_memory: false,
                supported_backends: vec![
                    BackendPreference::Vulkan,
                    BackendPreference::Rocm,
                    BackendPreference::Cpu,
                ],
                details: enif_hw::GpuDetails {
                    utilization_percent: Some(if runtime_installed { 64.0 } else { 4.0 }),
                    pcie_gen: Some(5),
                    pcie_gen_max: Some(5),
                    pcie_width: Some(16),
                    pcie_width_max: Some(16),
                    driver_version: Some("32.0.32029.2010".into()),
                    firmware_version: Some("113-APM7604SL-104".into()),
                    pci_bus_id: Some("0000:03:00.0".into()),
                    ..Default::default()
                },
            },
            GpuInfo {
                index: 1,
                name: "AMD Radeon(TM) Graphics".into(),
                vendor: GpuVendor::Amd,
                vram_total_bytes: 2 * GIB,
                vram_used_bytes: 240 * 1024 * 1024,
                vram_free_bytes: 1808 * 1024 * 1024,
                vram_budget_bytes: 2 * GIB,
                is_integrated: true,
                is_unified_memory: false,
                supported_backends: vec![BackendPreference::Vulkan, BackendPreference::Cpu],
                details: enif_hw::GpuDetails {
                    utilization_percent: Some(0.0),
                    pcie_gen: Some(4),
                    pcie_gen_max: Some(4),
                    pcie_width: Some(16),
                    pcie_width_max: Some(16),
                    driver_version: Some("32.0.21045.16010".into()),
                    firmware_version: Some("102-RAPHAEL-008".into()),
                    pci_bus_id: Some("0000:13:00.0".into()),
                    ..Default::default()
                },
            },
        ],
        recommended_backend: BackendPreference::Vulkan,
    };

    let now = Utc::now();
    let local_models = vec![
        LocalModel {
            id: "bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M".into(),
            display_name: "Qwen2.5-Coder-14B-Instruct".into(),
            path: PathBuf::from("models/bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf"),
            shard_paths: vec![PathBuf::from(
                "models/bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
            )],
            total_bytes: 8_980_000_000,
            modified_at: Some(now - Duration::hours(6)),
            quant: Some("Q4_K_M".into()),
            metadata: Some(GgufMetadata {
                version: 3,
                tensor_count: 579,
                kv_count: 34,
                architecture: Some("qwen2".into()),
                name: Some("Qwen2.5-Coder-14B-Instruct".into()),
                author: Some("Qwen".into()),
                file_type: Some(15),
                quant_label: Some("Q4_K_M".into()),
                block_count: Some(48),
                context_length: Some(131_072),
                embedding_length: Some(5120),
                attention_head_count: Some(40),
                attention_head_count_kv: Some(8),
                feed_forward_length: Some(13824),
                attention_key_length: None,
                attention_value_length: None,
                expert_count: None,
                expert_used_count: None,
                expert_feed_forward_length: None,
                expert_shared_feed_forward_length: None,
                leading_dense_block_count: None,
                vocab_size: Some(152_064),
                parameter_count: Some(14_700_000_000),
                is_embedding_model: false,
                is_rerank_model: false,
                supports_vision: false,
                has_chat_template: true,
                split_count: None,
                split_index: None,
                full_attention_interval: None,
                kv_heads_per_layer: None,
                sliding_window: None,
                sliding_window_pattern: None,
                kv_lora_rank: None,
                rope_dimension_count: None,
                nextn_predict_layers: None,
                generates_audio: false,
                tensor_summary: None,
                tensors: Vec::new(),
            }),
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: Some("bartowski/Qwen2.5-Coder-14B-Instruct-GGUF".into()),
            engine: enif_core::ModelEngine::LlamaCpp,
            sd_components: None,
            onnx: None,
        },
        LocalModel {
            id: "nomic-ai/nomic-embed-text-v1.5-Q8_0".into(),
            display_name: "nomic-embed-text-v1.5".into(),
            path: PathBuf::from("models/nomic-ai/nomic-embed-text-v1.5-Q8_0.gguf"),
            shard_paths: vec![PathBuf::from(
                "models/nomic-ai/nomic-embed-text-v1.5-Q8_0.gguf",
            )],
            total_bytes: 146_000_000,
            modified_at: Some(now - Duration::days(2)),
            quant: Some("Q8_0".into()),
            metadata: Some(GgufMetadata {
                version: 3,
                tensor_count: 112,
                kv_count: 22,
                architecture: Some("nomic-bert".into()),
                name: Some("nomic-embed-text-v1.5".into()),
                author: Some("Nomic".into()),
                file_type: Some(7),
                quant_label: Some("Q8_0".into()),
                block_count: Some(12),
                context_length: Some(8192),
                embedding_length: Some(768),
                attention_head_count: Some(12),
                attention_head_count_kv: Some(12),
                feed_forward_length: Some(3072),
                attention_key_length: None,
                attention_value_length: None,
                expert_count: None,
                expert_used_count: None,
                expert_feed_forward_length: None,
                expert_shared_feed_forward_length: None,
                leading_dense_block_count: None,
                vocab_size: Some(30522),
                parameter_count: Some(137_000_000),
                is_embedding_model: true,
                is_rerank_model: false,
                supports_vision: false,
                has_chat_template: false,
                split_count: None,
                split_index: None,
                full_attention_interval: None,
                kv_heads_per_layer: None,
                sliding_window: None,
                sliding_window_pattern: None,
                kv_lora_rank: None,
                rope_dimension_count: None,
                nextn_predict_layers: None,
                generates_audio: false,
                tensor_summary: None,
                tensors: Vec::new(),
            }),
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: Some("nomic-ai/nomic-embed-text-v1.5-GGUF".into()),
            engine: enif_core::ModelEngine::LlamaCpp,
            sd_components: None,
            onnx: None,
        },
        LocalModel {
            id: "bartowski/Llama-3.3-70B-Instruct-Q4_K_M".into(),
            display_name: "Llama-3.3-70B-Instruct".into(),
            path: PathBuf::from(
                "models/bartowski/Llama-3.3-70B-Instruct-Q4_K_M-00001-of-00002.gguf",
            ),
            shard_paths: vec![
                PathBuf::from("models/bartowski/Llama-3.3-70B-Instruct-Q4_K_M-00001-of-00002.gguf"),
                PathBuf::from("models/bartowski/Llama-3.3-70B-Instruct-Q4_K_M-00002-of-00002.gguf"),
            ],
            total_bytes: 42_500_000_000,
            modified_at: Some(now - Duration::days(5)),
            quant: Some("Q4_K_M".into()),
            metadata: Some(GgufMetadata {
                version: 3,
                tensor_count: 723,
                kv_count: 30,
                architecture: Some("llama".into()),
                name: Some("Llama-3.3-70B-Instruct".into()),
                author: Some("Meta".into()),
                file_type: Some(15),
                quant_label: Some("Q4_K_M".into()),
                block_count: Some(80),
                context_length: Some(131_072),
                embedding_length: Some(8192),
                attention_head_count: Some(64),
                attention_head_count_kv: Some(8),
                feed_forward_length: Some(28672),
                attention_key_length: None,
                attention_value_length: None,
                expert_count: None,
                expert_used_count: None,
                expert_feed_forward_length: None,
                expert_shared_feed_forward_length: None,
                leading_dense_block_count: None,
                vocab_size: Some(128_256),
                parameter_count: Some(70_600_000_000),
                is_embedding_model: false,
                is_rerank_model: false,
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
                generates_audio: false,
                tensor_summary: None,
                tensors: Vec::new(),
            }),
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: Some("bartowski/Llama-3.3-70B-Instruct-GGUF".into()),
            engine: enif_core::ModelEngine::LlamaCpp,
            sd_components: None,
            onnx: None,
        },
        LocalModel {
            id: "unsloth/Qwen4-35B-A3B-UD-IQ1_S".into(),
            display_name: "Qwen4-35B-A3B".into(),
            path: PathBuf::from(
                "models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
            ),
            shard_paths: vec![
                PathBuf::from(
                    "models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
                ),
                PathBuf::from(
                    "models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
                ),
            ],
            total_bytes: 21_272_334_624,
            modified_at: Some(now - Duration::hours(2)),
            quant: Some("IQ1_S".into()),
            metadata: Some(GgufMetadata {
                version: 3,
                tensor_count: 911,
                kv_count: 70,
                architecture: Some("qwen4exp".into()),
                name: Some("Qwen4-35B-A3B".into()),
                author: Some("Qwen".into()),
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
                is_rerank_model: false,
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
                generates_audio: false,
                tensor_summary: None,
                tensors: Vec::new(),
            }),
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: Some("unsloth/Qwen4-35B-A3B-GGUF".into()),
            engine: ModelEngine::LlamaCpp,
            sd_components: None,
            onnx: None,
        },
        LocalModel {
            id: "whisper/ggml-large-v3-turbo".into(),
            display_name: "ggml-large-v3-turbo".into(),
            path: PathBuf::from("models/whisper/ggml-large-v3-turbo.bin"),
            shard_paths: vec![PathBuf::from("models/whisper/ggml-large-v3-turbo.bin")],
            total_bytes: 1_620_000_000,
            modified_at: Some(now - Duration::hours(10)),
            quant: Some("F16".into()),
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: Some("ggerganov/whisper.cpp".into()),
            engine: ModelEngine::WhisperCpp,
            sd_components: None,
            onnx: None,
        },
        LocalModel {
            id: "flux/flux1-schnell-Q4_K_S".into(),
            display_name: "flux1-schnell-Q4_K_S".into(),
            path: PathBuf::from("models/flux/flux1-schnell-Q4_K_S.gguf"),
            shard_paths: vec![PathBuf::from("models/flux/flux1-schnell-Q4_K_S.gguf")],
            total_bytes: 6_810_000_000,
            modified_at: Some(now - Duration::days(1)),
            quant: Some("Q4_K_S".into()),
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: Some("city96/FLUX.1-schnell-gguf".into()),
            engine: ModelEngine::StableDiffusionCpp,
            sd_components: Some(SdModelComponents {
                vae_path: Some(PathBuf::from("models/flux/ae.safetensors")),
                clip_l_path: Some(PathBuf::from("models/flux/clip_l.safetensors")),
                clip_g_path: None,
                t5xxl_path: Some(PathBuf::from("models/flux/t5xxl_fp8_e4m3fn.safetensors")),
                llm_path: None,
                total_bytes: 5_400_000_000,
            }),
            onnx: None,
        },
    ];
    // A text-to-speech model: a small llama.cpp model whose projector generates audio.
    let mut local_models = local_models;
    let mut tts = local_models[1].clone();
    tts.id = "ggml-org/ZONOS3-Mini-Q8_0".into();
    tts.display_name = "ZONOS3-Mini".into();
    tts.path = PathBuf::from("models/ggml-org/ZONOS3-Mini-GGUF/ZONOS3-Mini-Q8_0.gguf");
    tts.shard_paths = vec![tts.path.clone()];
    tts.total_bytes = 855_000_000;
    tts.mmproj_path = Some(PathBuf::from(
        "models/ggml-org/ZONOS3-Mini-GGUF/mmproj-ZONOS3-Mini-F32.gguf",
    ));
    tts.mmproj_bytes = 1_142_000_000;
    tts.source_repo = Some("ggml-org/ZONOS3-Mini-GGUF".into());
    if let Some(meta) = tts.metadata.as_mut() {
        meta.architecture = Some("zonos3".into());
        meta.name = Some("ZONOS3-Mini".into());
        meta.parameter_count = Some(800_000_000);
        meta.is_embedding_model = false;
        meta.generates_audio = true;
    }
    local_models.push(tts);
    // A German CPU speech model for the built-in ONNX engine.
    let onnx_dir = PathBuf::from("models/apptor/apptor-tiny-tts-at");
    let mut onnx = local_models[1].clone();
    onnx.id = "apptor/apptor-tiny-tts-at/apptor-tiny-tts-at".into();
    onnx.display_name = "apptor-tiny-tts-at".into();
    onnx.path = onnx_dir.join("apptor-tiny-tts-at.onnx");
    onnx.shard_paths = vec![onnx.path.clone()];
    onnx.total_bytes = 50_400_000;
    onnx.quant = Some("ONNX".into());
    onnx.metadata = None;
    onnx.mmproj_path = None;
    onnx.mmproj_bytes = 0;
    onnx.source_repo = Some("apptor/apptor-tiny-tts-at".into());
    onnx.engine = ModelEngine::Onnx;
    onnx.onnx = Some(enif_core::OnnxSpeechModel {
        family: enif_core::OnnxFamily::TinyVocaGerman,
        task: enif_core::OnnxTask::Speech,
        voices: vec!["F2".into(), "M2".into()],
        sample_rate: 24_000,
        accent: true,
        g2p_path: Some(onnx_dir.join("apptor-g2p-de.onnx")),
        vocoder_path: Some(onnx_dir.join("apptor-vocos-de.int8.onnx")),
        phonemizer_dir: None,
        config_path: Some(onnx_dir.join("apptor-tiny-tts-at.json")),
        decoder_path: None,
        preprocessor_path: None,
        vocab_path: None,
        multilingual: None,
        companion_bytes: 29_000_000,
    });
    local_models.push(onnx);

    let qwen_preset = LoadPreset {
        context_length: 16384,
        kv_cache_k: KvCacheQuant::Q8_0,
        kv_cache_v: KvCacheQuant::Q8_0,
        ..Default::default()
    };
    let embed_preset = LoadPreset {
        context_length: 8192,
        embeddings: true,
        keep_loaded: true,
        load_on_startup: true,
        ..Default::default()
    };
    let whisper_preset = LoadPreset {
        keep_loaded: true,
        load_on_startup: true,
        flash_attention: true,
        whisper_language: Some("en".into()),
        ..Default::default()
    };
    let sd_preset = LoadPreset {
        sd_offload_to_cpu: true,
        sd_vae_tiling: true,
        sd_steps: Some(4),
        sd_cfg_scale: Some(1.0),
        ..Default::default()
    };
    config.model_presets.insert(
        "nomic-ai/nomic-embed-text-v1.5-Q8_0".into(),
        embed_preset.clone(),
    );
    config
        .model_presets
        .insert("whisper/ggml-large-v3-turbo".into(), whisper_preset.clone());
    config
        .model_presets
        .insert("flux/flux1-schnell-Q4_K_S".into(), sd_preset);

    let slots = vec![
        LoadedSlotInfo {
            slot_id: Uuid::new_v4(),
            model_id: "bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M".into(),
            display_name: "Qwen2.5-Coder-14B-Instruct".into(),
            model_path: local_models[0].path.clone(),
            port: 51204,
            pid: Some(18420),
            engine: enif_core::ModelEngine::LlamaCpp,
            backend: BackendPreference::Vulkan,
            preset: qwen_preset,
            moe_plan: None,
            launch_notes: Vec::new(),
            estimated_vram_bytes: 9_920_000_000,
            local_estimated_vram_bytes: None,
            vram_breakdown: Some(enif_runtime::VramBreakdown {
                weights_bytes: 8_980_000_000,
                kv_cache_bytes: 540_000_000,
                compute_bytes: 400_000_000,
            }),
            measured_vram_bytes: Some(9_640_000_000),
            status: SlotStatus::Ready,
            loaded_at: now - Duration::minutes(18),
            last_used_at: now - Duration::seconds(14),
            requests_served: 42,
            recent_logs: Vec::new(),
        },
        LoadedSlotInfo {
            slot_id: Uuid::new_v4(),
            model_id: "nomic-ai/nomic-embed-text-v1.5-Q8_0".into(),
            display_name: "nomic-embed-text-v1.5".into(),
            model_path: local_models[1].path.clone(),
            port: 51209,
            pid: Some(18495),
            engine: enif_core::ModelEngine::LlamaCpp,
            backend: BackendPreference::Vulkan,
            preset: embed_preset,
            moe_plan: None,
            launch_notes: Vec::new(),
            estimated_vram_bytes: 1_240_000_000,
            local_estimated_vram_bytes: None,
            vram_breakdown: Some(enif_runtime::VramBreakdown {
                weights_bytes: 150_000_000,
                kv_cache_bytes: 690_000_000,
                compute_bytes: 400_000_000,
            }),
            measured_vram_bytes: Some(1_020_000_000),
            status: SlotStatus::Ready,
            loaded_at: now - Duration::minutes(12),
            last_used_at: now - Duration::seconds(48),
            requests_served: 128,
            recent_logs: Vec::new(),
        },
        LoadedSlotInfo {
            slot_id: Uuid::new_v4(),
            model_id: "whisper/ggml-large-v3-turbo".into(),
            display_name: "ggml-large-v3-turbo".into(),
            model_path: local_models[4].path.clone(),
            port: 51214,
            pid: Some(18530),
            engine: ModelEngine::WhisperCpp,
            backend: BackendPreference::Vulkan,
            preset: whisper_preset,
            moe_plan: None,
            launch_notes: Vec::new(),
            estimated_vram_bytes: 1_940_000_000,
            local_estimated_vram_bytes: None,
            vram_breakdown: Some(enif_runtime::VramBreakdown {
                weights_bytes: 1_620_000_000,
                kv_cache_bytes: 0,
                compute_bytes: 320_000_000,
            }),
            measured_vram_bytes: Some(1_860_000_000),
            status: SlotStatus::Ready,
            loaded_at: now - Duration::minutes(18),
            last_used_at: now - Duration::seconds(24),
            requests_served: 19,
            recent_logs: Vec::new(),
        },
    ];

    let first_log_id = Uuid::new_v4();
    let request_logs = vec![
        RequestLogEntry {local_generation:None,
            id: first_log_id,
            timestamp: now - Duration::seconds(14),
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            model: "bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M".into(),
            status: 200,
            streaming: true,
            duration_ms: 2140,
            ttft_ms: Some(112),
            queue_ms: None,
            prompt_tokens: Some(418),
            completion_tokens: Some(134),
            tokens_per_sec: Some(66.1),
            request_preview: "Write a clean Rust function using tokio::select! to race a graceful shutdown signal against an axum server.".into(),
            response_preview: "Here is a concise pattern using `tokio::sync::oneshot` and `axum::serve(...).with_graceful_shutdown(...)` so connections drain cleanly...".into(),
            error: None,
            node: None,
            ..Default::default()
        },
        RequestLogEntry {local_generation:None,
            id: Uuid::new_v4(),
            timestamp: now - Duration::seconds(24),
            method: "POST".into(),
            path: "/v1/audio/transcriptions".into(),
            model: "whisper/ggml-large-v3-turbo".into(),
            status: 200,
            streaming: false,
            duration_ms: 184,
            ttft_ms: None,
            queue_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            tokens_per_sec: None,
            request_preview: "voice-note.wav (4.2s, en)".into(),
            response_preview: "Deploy the updated scheduler build to the GPU server and keep Whisper pinned.".into(),
            error: None,
            node: None,
            ..Default::default()
        },
        RequestLogEntry {local_generation:None,
            id: Uuid::new_v4(),
            timestamp: now - Duration::seconds(48),
            method: "POST".into(),
            path: "/v1/embeddings".into(),
            model: "nomic-ai/nomic-embed-text-v1.5-Q8_0".into(),
            status: 200,
            streaming: false,
            duration_ms: 26,
            ttft_ms: None,
            queue_ms: None,
            prompt_tokens: Some(92),
            completion_tokens: None,
            tokens_per_sec: None,
            request_preview: "Local OpenAI-compatible GGUF model hosting server telemetry".into(),
            response_preview: "[0.0142, -0.0391, 0.0884, ... (768 dims)]".into(),
            error: None,
            node: None,
            ..Default::default()
        },
        RequestLogEntry {local_generation:None,
            id: Uuid::new_v4(),
            timestamp: now - Duration::minutes(2),
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            model: "bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M".into(),
            status: 200,
            streaming: true,
            duration_ms: 3890,
            ttft_ms: Some(128),
            queue_ms: None,
            prompt_tokens: Some(1024),
            completion_tokens: Some(241),
            tokens_per_sec: Some(64.0),
            request_preview: "Summarize the GGUF v3 binary header layout and metadata value type tags.".into(),
            response_preview: "GGUF v3 begins with magic bytes `GGUF`, a u32 version (3), u64 tensor_count, and u64 metadata_kv_count...".into(),
            error: None,
            node: None,
            ..Default::default()
        },
        RequestLogEntry {local_generation:None,
            id: Uuid::new_v4(),
            timestamp: now - Duration::minutes(4),
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            model: "bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M".into(),
            status: 200,
            streaming: true,
            duration_ms: 1720,
            ttft_ms: Some(98),
            queue_ms: None,
            prompt_tokens: Some(312),
            completion_tokens: Some(108),
            tokens_per_sec: Some(67.8),
            request_preview: "Explain Vulkan cooperative matrix acceleration in llama.cpp.".into(),
            response_preview: "Cooperative matrix extensions allow subgroup-level matrix multiply-accumulate operations...".into(),
            error: None,
            node: None,
            ..Default::default()
        },
        RequestLogEntry {local_generation:None,
            id: Uuid::new_v4(),
            timestamp: now - Duration::minutes(6),
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            model: "bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M".into(),
            status: 200,
            streaming: true,
            duration_ms: 2650,
            ttft_ms: Some(118),
            queue_ms: None,
            prompt_tokens: Some(640),
            completion_tokens: Some(156),
            tokens_per_sec: Some(61.5),
            request_preview: "Generate a Cargo workspace deny.toml allowing MIT and Apache-2.0.".into(),
            response_preview: "Here is a clean deny.toml license allowlist...".into(),
            error: None,
            node: None,
            ..Default::default()
        },
    ];

    let hf_results = vec![
        HfRepoSummary {
            id: "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF".into(),
            author: "bartowski".into(),
            downloads: 412_300,
            likes: 648,
            trending_score: None,
            last_modified: Some("2026-11-12".into()),
            created_at: None,
            tags: vec!["gguf".into()],
            gated: false,
        },
        HfRepoSummary {
            id: "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF".into(),
            author: "unsloth".into(),
            downloads: 298_400,
            likes: 512,
            trending_score: None,
            last_modified: Some("2026-11-28".into()),
            created_at: None,
            tags: vec!["gguf".into()],
            gated: false,
        },
        HfRepoSummary {
            id: "bartowski/gemma-3-12b-it-GGUF".into(),
            author: "bartowski".into(),
            downloads: 184_900,
            likes: 329,
            trending_score: None,
            last_modified: Some("2026-12-01".into()),
            created_at: None,
            tags: vec!["gguf".into()],
            gated: false,
        },
    ];

    let hf_selected_files = vec![
        HfGgufOption {
            repo_id: "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF".into(),
            display_name: "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf".into(),
            quant: Some("Q4_K_M".into()),
            total_bytes: 8_980_000_000,
            parts: vec![HfFilePart {
                rfilename: "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf".into(),
                size: 8_980_000_000,
                sha256: None,
                source_repo: None,
            }],
            is_mmproj: false,
            is_draft: false,
            is_auxiliary: false,
        },
        HfGgufOption {
            repo_id: "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF".into(),
            display_name: "Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf".into(),
            quant: Some("Q5_K_M".into()),
            total_bytes: 10_510_000_000,
            parts: vec![HfFilePart {
                rfilename: "Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf".into(),
                size: 10_510_000_000,
                sha256: None,
                source_repo: None,
            }],
            is_mmproj: false,
            is_draft: false,
            is_auxiliary: false,
        },
        HfGgufOption {
            repo_id: "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF".into(),
            display_name: "Qwen2.5-Coder-14B-Instruct-Q8_0.gguf".into(),
            quant: Some("Q8_0".into()),
            total_bytes: 15_700_000_000,
            parts: vec![HfFilePart {
                rfilename: "Qwen2.5-Coder-14B-Instruct-Q8_0.gguf".into(),
                size: 15_700_000_000,
                sha256: None,
                source_repo: None,
            }],
            is_mmproj: false,
            is_draft: false,
            is_auxiliary: false,
        },
    ];

    let downloads = vec![DownloadTaskInfo {
        id: Uuid::new_v4(),
        repo_id: "bartowski/gemma-3-12b-it-GGUF".into(),
        display_name: "gemma-3-12b-it-Q4_K_M.gguf".into(),
        quant: Some("Q4_K_M".into()),
        dest_dir: PathBuf::from("models/bartowski/gemma-3-12b-it-GGUF"),
        downloaded_bytes: 4_820_000_000,
        total_bytes: 7_300_000_000,
        speed_bytes_per_sec: 84_500_000,
        status: DownloadStatus::Downloading,
        started_at: now - Duration::seconds(55),
        completed_files: Vec::new(),
    }];

    let llama_bin = runtime_installed.then(|| RuntimeBinary {
        engine: ModelEngine::LlamaCpp,
        path: PathBuf::from("runtime/vulkan/enif-b1/llama-server.exe"),
        library_path: None,
        backend: BackendPreference::Vulkan,
        version: Some("enif-b1".into()),
        source: RuntimeSource::Managed,
        channel: Some(enif_core::RuntimeChannel::EnifFork),
        capabilities: enif_runtime::RuntimeCapabilities { moe_pin: true },
    });
    let mut runtimes = HashMap::new();
    if let Some(bin) = &llama_bin {
        runtimes.insert(ModelEngine::LlamaCpp, bin.clone());
        runtimes.insert(
            ModelEngine::WhisperCpp,
            RuntimeBinary {
                engine: ModelEngine::WhisperCpp,
                path: PathBuf::from("runtime/whisper/vulkan/b5907/whisper-server.exe"),
                library_path: None,
                backend: BackendPreference::Vulkan,
                version: Some("b5907".into()),
                source: RuntimeSource::Managed,
                channel: None,
                capabilities: Default::default(),
            },
        );
        runtimes.insert(
            ModelEngine::Onnx,
            RuntimeBinary {
                engine: ModelEngine::Onnx,
                path: PathBuf::from("enif.exe"),
                library_path: Some(PathBuf::from(
                    "runtime/onnx/cpu/v1.32.0/onnxruntime-win-x64-1.32.0/lib/onnxruntime.dll",
                )),
                backend: BackendPreference::Cpu,
                version: Some("v1.32.0".into()),
                source: RuntimeSource::Managed,
                channel: None,
                capabilities: Default::default(),
            },
        );
        runtimes.insert(
            ModelEngine::StableDiffusionCpp,
            RuntimeBinary {
                engine: ModelEngine::StableDiffusionCpp,
                path: PathBuf::from("runtime/sd/vulkan/master-1243/sd-server.exe"),
                library_path: None,
                backend: BackendPreference::Vulkan,
                version: Some("master-1243".into()),
                source: RuntimeSource::Managed,
                channel: None,
                capabilities: Default::default(),
            },
        );
    }

    let hf_detailed_results = vec![
        HfRepoSearchResult {
            repo: hf_results[0].clone(),
            files: vec![HfGgufOptionSummary {
                repo_id: "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF".into(),
                display_name: "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf".into(),
                quant: Some("Q4_K_M".into()),
                total_bytes: 8_980_000_000,
                part_count: 1,
                is_mmproj: false,
                is_draft: false,
                is_auxiliary: false,
            }],
            files_error: false,
            safetensors_total_bytes: None,
            safetensors_count: None,
        },
        HfRepoSearchResult {
            repo: hf_results[1].clone(),
            files: vec![HfGgufOptionSummary {
                repo_id: "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF".into(),
                display_name: "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf".into(),
                quant: Some("Q4_K_M".into()),
                total_bytes: 8_990_000_000,
                part_count: 1,
                is_mmproj: false,
                is_draft: false,
                is_auxiliary: false,
            }],
            files_error: false,
            safetensors_total_bytes: None,
            safetensors_count: None,
        },
        HfRepoSearchResult {
            repo: hf_results[2].clone(),
            files: vec![HfGgufOptionSummary {
                repo_id: "bartowski/gemma-3-12b-it-GGUF".into(),
                display_name: "gemma-3-12b-it-Q4_K_M.gguf".into(),
                quant: Some("Q4_K_M".into()),
                total_bytes: 7_300_000_000,
                part_count: 1,
                is_mmproj: false,
                is_draft: false,
                is_auxiliary: false,
            }],
            files_error: false,
            safetensors_total_bytes: None,
            safetensors_count: None,
        },
    ];

    let converter_tools = runtime_installed.then(|| ConverterToolsStatus {
        llama_quantize: Some(PathBuf::from("runtime/vulkan/enif-b1/llama-quantize.exe")),
        llama_imatrix: Some(PathBuf::from("runtime/vulkan/enif-b1/llama-imatrix.exe")),
        gguf_converter: ConverterToolStatus {
            kind: ConverterToolKind::GgufConverter,
            supported: true,
            unsupported_reason: None,
            installed: true,
            version: Some("enif-b1".into()),
            python_path: Some(PathBuf::from(
                "runtime/converters/gguf/.venv/Scripts/python.exe",
            )),
            script_path: Some(PathBuf::from(
                "runtime/converters/gguf/convert_hf_to_gguf.py",
            )),
            uv_path: Some(PathBuf::from("runtime/tools/uv.exe")),
        },
        mlx_converter: ConverterToolStatus {
            kind: ConverterToolKind::MlxConverter,
            supported: enif_runtime::is_mlx_supported(),
            unsupported_reason: (!enif_runtime::is_mlx_supported())
                .then(|| "Apple Silicon macOS only".into()),
            installed: false,
            version: None,
            python_path: None,
            script_path: None,
            uv_path: None,
        },
    });

    let convert_plan = Some(QuantPlanEstimate {
        recommended_quant: "Q4_K_M".into(),
        recipe: QuantRecipe::FitServer,
        estimated_output_bytes: 8_980_000_000,
        estimated_peak_scratch_bytes: 19_400_000_000,
        available_disk_bytes: Some(412_000_000_000),
        disk_space_ok: true,
        estimated_fit: VramFitLevel::FullGpu,
        source_is_lossy: false,
        warnings: vec![],
        tensor_type_rules: vec![],
    });

    let convert_job = Some(ConvertJobStatus {
        id: Uuid::new_v4(),
        kind: ConversionKind::QuantizeGguf,
        source_label: "bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M".into(),
        target_label: "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf".into(),
        phase: ConvertPhase::Quantizing,
        progress: 0.64,
        step_label: "Quantizing tensors (371 / 579)".into(),
        output_path: None,
        output_bytes: None,
        started_at: now - Duration::seconds(48),
        finished_at: None,
        error: None,
        logs: vec![
            "llama-quantize: loading model metadata from source GGUF...".into(),
            "enif: recipe=fit_server target=Q4_K_M imatrix=enabled".into(),
            "[ 120/579] blk.9.attn_q.weight   — [Q4_K_M] 2.14 bpw".into(),
            "[ 240/579] blk.19.ffn_gate.weight — [Q4_K_M] 4.82 bpw".into(),
            "[ 371/579] blk.30.ffn_down.weight — [Q4_K_M] 4.79 bpw".into(),
        ],
    });

    EnifApp {
        bridge: None,
        management:Default::default(),
        custom_chrome: true,
        dark: true,
        config,
        nav,
        models_subtab,
        server_running: true,
        server_endpoint: "http://127.0.0.1:1234/v1".into(),
        server_error: None,
        hardware: hw,
        runtime_binary: llama_bin,
        runtimes,
        runtime_install_progress: None,
        pending_load_after_install: None,
        local_models,
        slots: if runtime_installed { slots } else { Vec::new() },
        scheduler: if runtime_installed {
            enif_runtime::SchedulerSnapshot {
                models: vec![
                    enif_runtime::ScheduledModel {placement:enif_runtime::scheduler::Placement{
reason:"Runtime placement".into(),
health:Some("Passed in 92 ms".into()),
profile:enif_runtime::scheduler::Profile{load_ms:3100,tokens_per_sec:Some(43.2),..Default::default()},
..Default::default()},
                        model_id: "bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M".into(),
                        phase: enif_runtime::ModelPhase::Draining,
                        in_flight: 2,
                        vram_bytes: 9_920_000_000,
                        pinned: false,
                        cpu_only: false,
                    },
                    enif_runtime::ScheduledModel {placement:Default::default(),
                        model_id: "nomic-ai/nomic-embed-text-v1.5-Q8_0".into(),
                        phase: enif_runtime::ModelPhase::Ready,
                        in_flight: 0,
                        vram_bytes: 1_230_000_000,
                        pinned: true,
                        cpu_only: false,
                    },
                    enif_runtime::ScheduledModel {placement:Default::default(),
                        model_id: "whisper/ggml-large-v3-turbo".into(),
                        phase: enif_runtime::ModelPhase::Ready,
                        in_flight: 0,
                        vram_bytes: 1_940_000_000,
                        pinned: true,
                        cpu_only: false,
                    },
                ],
                queue: vec![
                    enif_runtime::QueuedRequest {
                        model_id: "bartowski/Llama-3.3-70B-Instruct-Q4_K_M".into(),
                        waiting_ms: 4_200,
                        position: 1,
                        estimated_wait_ms: Some(12_000),
                        client: None,
                    },
                    enif_runtime::QueuedRequest {
                        model_id: "bartowski/Llama-3.3-70B-Instruct-Q4_K_M".into(),
                        waiting_ms: 1_900,
                        position: 2,
                        estimated_wait_ms: Some(14_000),
                        client: None,
                    },
                ],
                vram_budget_bytes: Some(16_340_000_000),
                max_loaded_models: 4,
            }
        } else {
            enif_runtime::SchedulerSnapshot::default()
        },
        request_logs: if runtime_installed {
            request_logs
        } else {
            Vec::new()
        },
        quick_load_model_id: Some("bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M".into()),
        show_api_key: false,
        show_server_settings: false,
        snippet_lang: SnippetLang::Curl,
        log_filter: String::new(),
        selected_log_id: runtime_installed.then_some(first_log_id),
        local_model_filter: String::new(),
        selected_preset_target: Some("unsloth/Qwen4-35B-A3B-UD-IQ1_S".into()),
        hf_query: "Qwen2.5-Coder".into(),
        hf_format: HfSearchFormat::Gguf,
        hf_sort: HfSearchSort::Downloads,
        hf_direction: HfSearchDirection::Desc,
        hf_searching: false,
        hf_error: None,
        hf_results,
        hf_detailed_results,
        hf_selected_repo: Some("bartowski/Qwen2.5-Coder-14B-Instruct-GGUF".into()),
        hf_loading_files: false,
        hf_selected_files,
        downloads,
        converter_tools,
        converter_install: ConverterInstallStatus::default(),
        convert_job,
        convert_mode: ConversionKind::QuantizeGguf,
        convert_model_id: "bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M".into(),
        convert_source_local: false,
        convert_hf_repo: "Qwen/Qwen2.5-Coder-14B-Instruct".into(),
        convert_hf_revision: String::new(),
        convert_local_dir: String::new(),
        convert_out_type: SafetensorsOutType::Q8_0,
        convert_quantize_after: true,
        convert_recipe: QuantRecipe::FitServer,
        convert_quant: "Q4_K_M".into(),
        convert_imatrix: false,
        convert_calibration_file: String::new(),
        convert_mlx_bits: 4,
        convert_mlx_group_size: 64,
        convert_output_name: String::new(),
        convert_delete_source: false,
        convert_keep_intermediate: false,
        convert_keep_source: false,
        convert_allow_requantize: false,
        convert_hf_info: None,
        convert_hf_error: None,
        convert_hf_loading: false,
        convert_plan,
        convert_plan_error: None,
        playground_model: Some("bartowski/Qwen2.5-Coder-14B-Instruct-Q4_K_M".into()),
        playground_system_prompt: "You are a concise, accurate systems engineering assistant.".into(),
        playground_temperature: 0.2,
        playground_max_tokens: 512,
        playground_input: String::new(),
        playground_documents: "Fresh fruit\nA railway station".into(),
        playground_image: None,
        playground_messages: vec![
            PlaygroundMessage {
                role: "user".into(),
                content: "Sanity-check: return the exact OpenAI chat completions endpoint path and confirm JSON mode works.".into(),
            },
            PlaygroundMessage {
                role: "assistant".into(),
                content: "Endpoint: `POST /v1/chat/completions` — streaming SSE, tool calling, and structured JSON schema outputs are active on this slot.".into(),
            },
        ],
        playground_streaming: false,
        playground_last_metrics: Some((Some(112), Some(66.1))),
        toast: None,
        tune_status: None,
        tune_model_id: None,
        runtime_build_draft: String::new(),
        minimize_to_tray: false,
        tray_quitting: false,
        available_update: None,
        update_checking: false,
        update_installing: false,
        update_ready_to_close: false,
        canvas_size: eframe::egui::Vec2::ZERO,
        clipboard_primed: false,
    }
}

#[test]
#[ignore]
fn render_all_screenshots() {
    let out_dir = std::env::var_os("ENIF_SCREENSHOT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("enif-screenshots"));
    std::fs::create_dir_all(&out_dir).expect("create screenshot output dir");

    const FULL: eframe::egui::Vec2 = vec2(1380.0, 860.0);
    const COMPACT: eframe::egui::Vec2 = vec2(1040.0, 680.0);
    let cases = [
        (
            "01_server_home.png",
            NavTab::Server,
            ModelsSubTab::Local,
            true,
            FULL,
            true,
            None::<&str>,
        ),
        (
            "02_server_first_run_onboarding.png",
            NavTab::Server,
            ModelsSubTab::Local,
            false,
            FULL,
            true,
            None,
        ),
        (
            "03_models_local.png",
            NavTab::Models,
            ModelsSubTab::Local,
            true,
            FULL,
            true,
            None,
        ),
        (
            "models_tune_dark.png",
            NavTab::Models,
            ModelsSubTab::Tune,
            true,
            FULL,
            true,
            None,
        ),
        (
            "models_dark.png",
            NavTab::Models,
            ModelsSubTab::Local,
            true,
            vec2(1440.0, 900.0),
            true,
            None,
        ),
        (
            "04_models_discover_hf.png",
            NavTab::Models,
            ModelsSubTab::Discover,
            true,
            FULL,
            true,
            None,
        ),
        (
            "models_convert_dark.png",
            NavTab::Models,
            ModelsSubTab::Convert,
            true,
            vec2(1440.0, 900.0),
            true,
            None,
        ),
        (
            "models_discover_dark.png",
            NavTab::Models,
            ModelsSubTab::Discover,
            true,
            vec2(1440.0, 900.0),
            true,
            None,
        ),
        (
            "05_models_downloads.png",
            NavTab::Models,
            ModelsSubTab::Downloads,
            true,
            FULL,
            true,
            None,
        ),
        (
            "06_presets.png",
            NavTab::Presets,
            ModelsSubTab::Local,
            true,
            FULL,
            true,
            None,
        ),
        (
            "06b_hardware_runtime.png",
            NavTab::Hardware,
            ModelsSubTab::Local,
            true,
            FULL,
            true,
            None,
        ),
        (
            "hardware_dark.png",
            NavTab::Hardware,
            ModelsSubTab::Local,
            true,
            vec2(1440.0, 900.0),
            true,
            None,
        ),
        (
            "06c_presets_whisper.png",
            NavTab::Presets,
            ModelsSubTab::Local,
            true,
            FULL,
            true,
            Some("whisper/ggml-large-v3-turbo"),
        ),
        (
            "06d_presets_sd.png",
            NavTab::Presets,
            ModelsSubTab::Local,
            true,
            FULL,
            true,
            Some("flux/flux1-schnell-Q4_K_S"),
        ),
        (
            "07_playground.png",
            NavTab::Playground,
            ModelsSubTab::Local,
            true,
            FULL,
            true,
            None,
        ),
        (
            "07a_routing.png",
            NavTab::Routing,
            ModelsSubTab::Local,
            true,
            FULL,
            true,
            None,
        ),
        (
            "07b_providers.png",
            NavTab::Providers,
            ModelsSubTab::Local,
            true,
            COMPACT,
            true,
            None,
        ),
        (
            "07c_cluster.png",
            NavTab::Cluster,
            ModelsSubTab::Local,
            true,
            COMPACT,
            true,
            None,
        ),
        (
            "07d_statistics.png",
            NavTab::Statistics,
            ModelsSubTab::Local,
            true,
            FULL,
            true,
            None,
        ),
        (
            "08_server_compact.png",
            NavTab::Server,
            ModelsSubTab::Local,
            true,
            COMPACT,
            true,
            None,
        ),
        (
            "09_server_light.png",
            NavTab::Server,
            ModelsSubTab::Local,
            true,
            FULL,
            false,
            None,
        ),
    ];

    for (file_name, nav, subtab, runtime_installed, size, dark, preset_target) in cases {
        let mut harness = Harness::builder()
            .with_size(size)
            .with_pixels_per_point(1.0)
            .allow_missing_glyphs()
            .with_accessibility_check(false)
            .with_render_cursor(false)
            .wgpu()
            .build_eframe(move |cc| {
                install_theme(&cc.egui_ctx);
                apply_palette(&cc.egui_ctx, dark);
                let mut app = fixture_app(nav, subtab, runtime_installed);
                if nav == NavTab::Statistics {
                    let store = enif_server::usage::UsageStore::in_memory();
                    for row in &app.request_logs {
                        store.record(row);
                    }
                    app.management.stats =
                        Some(Box::new(store.report(enif_server::usage::StatsRange::Day)));
                    app.management.history = vec![(
                        chrono::Utc::now().timestamp() as u64,
                        "ggml-large-v3-turbo".into(),
                        "Ready".into(),
                    )];
                }
                if nav == NavTab::Routing {
                    app.config.presets.push(enif_core::RoutePreset {
                        name: "coding".into(),
                        aliases: vec!["code-*".into()],
                        targets: vec!["coder".into(), "cloud/backup".into()],
                        ..Default::default()
                    });
                }
                if nav == NavTab::Providers {
                    app.config.providers.push(enif_core::ProviderConfig {
                        name: "cloud".into(),
                        base_url: "https://api.example.org/v1".into(),
                        models: vec![enif_core::ProviderModel {
                            id: "backup".into(),
                            ..Default::default()
                        }],
                        ..Default::default()
                    });
                }
                if nav == NavTab::Cluster {
                    app.config.cluster.enabled = true;
                    app.config.cluster.nodes.push(enif_core::ClusterNode {
                        name: "worker".into(),
                        url: "http://worker.example.org:1234".into(),
                        ..Default::default()
                    });
                }
                if let Some(target) = preset_target {
                    app.selected_preset_target = Some(target.to_string());
                }
                if nav == NavTab::Models && subtab == ModelsSubTab::Tune {
                    let target_id = app
                        .local_models
                        .first()
                        .map(|m| m.id.clone())
                        .unwrap_or_default();
                    let base = LoadPreset {
                        ubatch_size: 512,
                        flash_attention: false,
                        ..LoadPreset::default()
                    };
                    let mut fast = base.clone();
                    fast.ubatch_size = 2048;
                    fast.flash_attention = true;
                    fast.kv_cache_k = KvCacheQuant::Q8_0;
                    fast.kv_cache_v = KvCacheQuant::Q8_0;
                    fast.moe_direct_io = enif_core::MoeDirectIoMode::ForceOn;
                    let mut mtp = fast.clone();
                    mtp.speculative = enif_core::SpeculativeMode::Mtp;
                    app.tune_model_id = Some(target_id.clone());
                    app.tune_status = Some(enif_server::tuner::TuneStatus {
                        model_id: target_id,
                        engine: ModelEngine::LlamaCpp,
                        phase: enif_server::tuner::TunePhase::Done,
                        stop_reason: None,
                        error: None,
                        restore_error: None,
                        started_at: chrono::Utc::now() - Duration::seconds(245),
                        finished_at: Some(chrono::Utc::now()),
                        planned: 3,
                        trials: vec![
                            enif_server::tuner::TuneTrial {
                                preset: base,
                                baseline: true,
                                running: false,
                                moe_action: Some(enif_core::MoeOffloadAction::FirstNLayers(12)),
                                moe_cache_mib: Some(0),
                                moe_pin_mib: None,
                                prefill_tps: Some(820.0),
                                decode_tps: Some(26.4),
                                prompt_tokens: Some(4096),
                                error: None,
                                host_expert_mib: Some(12_000),
                            },
                            enif_server::tuner::TuneTrial {
                                preset: fast,
                                baseline: false,
                                running: false,
                                moe_action: Some(enif_core::MoeOffloadAction::FirstNLayers(10)),
                                moe_cache_mib: Some(2048),
                                moe_pin_mib: None,
                                prefill_tps: Some(1280.0),
                                decode_tps: Some(31.8),
                                prompt_tokens: Some(4096),
                                error: None,
                                host_expert_mib: Some(10_000),
                            },
                            enif_server::tuner::TuneTrial {
                                preset: mtp,
                                baseline: false,
                                running: false,
                                moe_action: Some(enif_core::MoeOffloadAction::FirstNLayers(10)),
                                moe_cache_mib: Some(2048),
                                moe_pin_mib: None,
                                prefill_tps: Some(1210.0),
                                decode_tps: Some(42.6),
                                prompt_tokens: Some(4096),
                                error: None,
                                host_expert_mib: Some(10_000),
                            },
                        ],
                        best_balanced: Some(2),
                        best_replies: Some(2),
                        best_long_prompts: Some(1),
                    });
                }
                app.dark = dark;
                app
            });
        harness.run_steps(3);
        let image = harness.render().expect("render offscreen screenshot");
        let path = out_dir.join(file_name);
        image.save(&path).expect("save screenshot png");
        println!("Saved screenshot: {}", path.display());
    }
}
