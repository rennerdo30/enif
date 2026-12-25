pub mod backend;
mod child_guard;
pub mod installer;
pub mod manager;
pub mod scheduler;
pub mod tools;

pub use backend::{
    InferenceBackend, LaunchNote, LaunchSpec, LlamaServerBackend, MlxServerBackend, OnnxBackend,
    SdServerBackend, WhisperServerBackend, expert_stats_path,
};
pub use installer::{
    InstallError, RuntimeBinary, RuntimeCapabilities, RuntimeSource, discover_all_runtimes,
    discover_runtime, discover_runtime_for, discover_silero_vad, ensure_silero_vad,
    install_engine_runtime, install_llama_cpp, install_onnx_runtime, onnx_library_name,
    probe_capabilities, resolve_onnx_cli_path, rollback_engine_runtime, rollback_runtime,
    server_binary_name, silero_vad_path,
};
pub use manager::{
    LoadedSlotInfo, RuntimeError, RuntimeManager, SlotStatus, VramBreakdown,
    estimate_slot_vram_bytes,
};
pub use scheduler::{
    HardwareProbe, Lease, ModelPhase, QueuedRequest, RequestPriority, ScheduleError,
    ScheduledModel, Scheduler, SchedulerSnapshot,
};
pub use tools::{
    ConverterInstallStatus, ConverterToolKind, ConverterToolStatus, ConverterToolsStatus,
    LlamaToolBinaries, MLX_KV_QUANT_UNSUPPORTED, discover_converter_tools, discover_llama_tools,
    ensure_mlx_server_launcher, free_disk_bytes, install_converter_tool, is_mlx_supported,
    venv_python_path,
};
