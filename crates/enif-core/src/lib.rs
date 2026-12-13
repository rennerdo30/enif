pub mod config;
pub mod gguf;
pub mod models;
pub mod vram;

pub use config::{
    AppConfig, BackendPreference, ConfigError, KvCacheQuant, LoadPreset, MoeDirectIoMode,
    MoeOffloadMode, RopeScaling, ServerConfig, SplitMode, default_config_path, default_data_dir,
    default_models_dir, default_runtime_dir,
};
pub use gguf::{
    GgufError, GgufMetadata, bits_per_weight, file_type_to_label, infer_quant_from_filename,
    parse_gguf_file, parse_gguf_reader,
};
pub use models::{
    LocalModel, ModelError, format_bytes, format_params, import_local_gguf,
    is_auxiliary_gguf_filename, scan_model_directories,
};
pub use vram::{
    MoeOffloadAction, MoePlan, VramEstimate, VramFitLevel, estimate_vram_fit, resolve_moe_plan,
};
