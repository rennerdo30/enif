pub mod config;
pub mod convert;
pub mod gguf;
pub mod models;
pub mod onnx;
pub mod vram;

pub use config::{
    AUTO_PARALLEL_SLOTS, AppConfig, AuthConfig, BackendPreference, ClusterConfig, ClusterNode,
    ConfigError, KvCacheQuant, LoadPreset, MlxDistributedBackend, MlxDistributedConfig,
    MlxParallelStrategy, ModelEngine, ModelVariant, MoeDirectIoMode, MoeOffloadMode, OidcConfig,
    ProviderConfig, ProviderKind, ProviderModel, ProxyAuthConfig, ReasoningEffort, Role,
    RopeScaling, RouteCondition, RoutePreset, RouteRequestSettings, RouteRule, RuntimeChannel,
    ServerConfig, SpeculativeMode, SplitMode, WebConfig, default_config_path, default_data_dir,
    default_models_dir, default_runtime_dir, write_private_file,
};
pub use convert::{
    ConversionKind, ImatrixConfig, MlxQuantConfig, QuantPlanEstimate, QuantRecipe,
    SUPPORTED_GGUF_QUANTS, SafetensorsOutType, SafetensorsSource, TensorTypeOverride,
    estimate_quantized_bytes, estimate_safetensors_plan, is_lossy_quant, is_valid_gguf_quant,
    is_valid_tensor_pattern, moe_dynamic_tensor_rules, plan_gguf_quant,
};
pub use gguf::{
    GgufError, GgufMetadata, bits_per_weight, file_type_to_label, infer_quant_from_filename,
    parse_gguf_file, parse_gguf_reader,
};
pub use models::{
    LocalModel, ModelError, SdModelComponents, format_bytes, format_params, import_local_gguf,
    is_auxiliary_gguf_filename, scan_model_directories, with_variants,
};
pub use onnx::{OnnxFamily, OnnxFileKind, OnnxSpeechModel, OnnxTask, classify_onnx_file};
pub use vram::{
    MoeOffloadAction, MoePlan, VramEstimate, VramFitLevel, cpu_pinned_bytes, estimate_model_vram,
    estimate_vram_fit, gpu_weight_bytes, moe_layer_split, resolve_moe_plan,
};
