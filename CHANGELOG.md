# Changelog

## 0.1.0-beta.2

- **Fixed: copy and paste in text fields.** Text copied in Enif (Ctrl+C, Ctrl+X, the Copy buttons) now reaches the system clipboard, and Ctrl+V / Shift+Insert paste text copied in any other program. Before, both only worked inside Enif.

## 0.1.0-beta.1

First public beta of **Enif** — a fast, server-first, cross-platform desktop UI and CLI in Rust for hosting and managing local AI models.

- **Local OpenAI-compatible API server (`enif-server`):** `/v1/models`, `/v1/chat/completions` (SSE streaming, tool calling, JSON schema, vision pass-through), `/v1/completions`, `/v1/embeddings`, plus `/v1/responses` and Anthropic `/v1/messages` compatibility shims. Configurable bind host (`127.0.0.1` / LAN `0.0.0.0`), port, CORS toggle, optional Bearer API key, JIT auto-load, idle TTL VRAM eviction, and live request telemetry (TTFT, tok/s, prompt/completion tokens).
- **Hardware & Runtime Manager (`enif-hw`, `enif-runtime`):** Cross-platform GPU/VRAM/RAM/CPU telemetry (64-bit DXGI on Windows, DRM sysfs / `nvidia-smi` on Linux, Apple Silicon Metal unified memory on macOS), multi-slot `llama-server` supervision, one-click official `llama.cpp` backend installation (CUDA, Vulkan, ROCm, Metal, CPU), and per-model load presets (`n_gpu_layers`, `n_ctx`, Flash Attention, KV cache quantization, batch/ubatch, threads, `mmap`/`mlock`, RoPE scaling, multi-GPU split).
- **GGUF Library & Hugging Face Hub (`enif-core`, `enif-hf`):** Pure-Rust GGUF v2/v3 metadata header parser, local folder scanning & import, multi-part shard grouping, auxiliary file filtering (`mmproj`, `mtp-*`, `imatrix`, `vocab`), pre-download VRAM fit estimates, and resumable SHA-256 verified downloads.
- **Modern Desktop UI (`enif-gui`):** Native Windows 11 borderless frame chrome with Snap Layouts support, Light & Dark themes, custom controls, live VRAM allocation map, throughput area chart, syntax-highlighted `curl`/Python/TypeScript snippets, live request inspector, and a compact secondary Playground scratchpad.
- **CLI (`enif`):** `serve`, `ls`, `ps`, `load`, `unload`, `search`, `pull`, `hw`, `runtime status|install`.
- **Installer & Auto-Update (`enif-update`, `installer/enif.nsi`):** Per-user Windows NSIS 3 setup (no admin rights required) shipping both `enif-gui.exe` and `enif.exe`, portable Windows/macOS/Linux archives, and in-app GitHub release update checks with `SHA256SUMS.txt` verification and silent `/S /UPDATE` restart.
