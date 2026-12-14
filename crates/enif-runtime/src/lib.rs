pub mod backend;
mod child_guard;
pub mod installer;
pub mod manager;
pub mod scheduler;

pub use backend::{InferenceBackend, LaunchNote, LaunchSpec, LlamaServerBackend};
pub use installer::{
    InstallError, RuntimeBinary, RuntimeSource, discover_runtime, install_llama_cpp,
    rollback_runtime, server_binary_name,
};
pub use manager::{
    LoadedSlotInfo, RuntimeError, RuntimeManager, SlotStatus, VramBreakdown,
    estimate_slot_vram_bytes,
};
pub use scheduler::{
    HardwareProbe, Lease, ModelPhase, QueuedRequest, ScheduleError, ScheduledModel, Scheduler,
    SchedulerSnapshot,
};
