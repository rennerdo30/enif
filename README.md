# Enif

A fast, server-first, cross-platform desktop UI and CLI in Rust for hosting and managing local AI models.

- **Server-first:** One-click local OpenAI-compatible HTTP API (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, plus `/v1/responses` and `/v1/messages` shims) with live request/token telemetry, multi-model slots, JIT auto-load, and idle VRAM eviction.
- **Hardware-native:** Cross-platform support for Windows, Linux, and macOS with NVIDIA (CUDA), AMD (Vulkan/ROCm), Apple Silicon (Metal), and CPU inference backends.
- **Model management:** Integrated Hugging Face Hub GGUF discovery with pre-download VRAM fit estimates, resumable downloads with SHA256 verification, and manual local `.gguf` import.
- **Lightweight test playground:** Secondary scratchpad tab for sanity-checking loaded models without cluttering the hosting workflow.

## Quick Start

- **Windows (batch — double-click or run from terminal):**
  ```bat
  scripts\run.bat
  scripts\run.bat --release
  scripts\run.bat cli serve
  scripts\run.bat cli hw
  ```
- **Windows (PowerShell):**
  ```powershell
  .\scripts\run.ps1
  .\scripts\run.ps1 -Release
  .\scripts\run.ps1 cli serve
  ```
- **Linux / macOS:**
  ```bash
  ./scripts/run.sh
  ./scripts/run.sh --release
  ./scripts/run.sh cli serve
  ```

## Local Development

Copy `.cargo/config.example.toml` to `.cargo/config.toml` (gitignored) to customize local target directories or build caches.

## License

MIT
