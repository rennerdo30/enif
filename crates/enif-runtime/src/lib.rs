pub mod backend;
mod child_guard;
pub mod installer;
pub mod manager;
pub mod scheduler;

pub use backend::{
    InferenceBackend, LaunchNote, LaunchSpec, LlamaServerBackend, expert_stats_path,
};
pub use installer::{
    InstallError, RuntimeBinary, RuntimeCapabilities, RuntimeSource, discover_runtime,
    install_llama_cpp, probe_capabilities, rollback_runtime, server_binary_name,
};
pub use manager::{
    LoadedSlotInfo, RuntimeError, RuntimeManager, SlotStatus, VramBreakdown,
    estimate_slot_vram_bytes,
};
pub use scheduler::{
    HardwareProbe, Lease, ModelPhase, QueuedRequest, ScheduleError, ScheduledModel, Scheduler,
    SchedulerSnapshot,
};
