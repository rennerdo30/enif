# Enif

A fast, server-first, cross-platform desktop UI and CLI in Rust for hosting and managing local AI models.

- **Server-first:** One-click local OpenAI-compatible HTTP API (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`) with live request/token telemetry, multi-model slots, and idle VRAM eviction.
- **Hardware-native:** Cross-platform support for Windows, Linux, and macOS with NVIDIA (CUDA), AMD (Vulkan/ROCm), Apple Silicon (Metal), and CPU inference backends.
- **Model management:** Integrated Hugging Face Hub GGUF discovery with pre-download VRAM fit estimates, resumable downloads, and manual local `.gguf` import.
- **Lightweight test playground:** Secondary scratchpad tab for sanity-checking loaded models without cluttering the hosting workflow.

## Local Development

Copy `.cargo/config.example.toml` to `.cargo/config.toml` (gitignored) to customize local target directories or build caches.

## License

MIT
