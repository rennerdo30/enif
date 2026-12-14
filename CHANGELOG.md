# Changelog

## Unreleased

- **New: Statistics page.** Every `/v1` request is kept in hourly totals that survive restarts (90 days): requests and failures, input and output tokens, prompt cache hits (llama.cpp KV cache reuse and provider prompt caching), response time and first-token percentiles, generation and prefill speed, time spent waiting for model swaps and estimated cost, over 24 hours to 90 days, broken down by model, client (account, API key or address), server and endpoint, plus the most recent failures with their reasons. `GET /api/stats?range=24h|7d|30d|90d`.
- **New: see what fills GPU memory.** The Models in memory card shows each model's real GPU memory use (measured through the NVIDIA driver, or the kernel's DRM accounting for AMD and Intel on Linux), memory taken by other applications, free space, a meter per GPU on multi-GPU servers, and what each model's plan consists of (weights, KV cache with its type, compute buffers).
- **Fixed: KV cache estimates for hybrid models.** Models that mix attention with recurrent or linear-attention layers (Qwen3-Next and newer Qwen hybrids, Jamba-style models) only reserve KV cache for their attention layers, so long contexts no longer look several times larger than they are and no longer block other models from loading.

## 0.1.0-beta.3

- **New: cluster mode for several GPU servers.** One Enif server can load-balance `/v1` requests across other Enif servers: requests go to the server that already has the model loaded or can load it with the least waiting, busy models get a second copy on a server with free GPU memory, failed servers are skipped, and `/v1/models` lists every server's models. Add nodes and watch their GPUs, loaded models and requests on the new **Cluster** page; the request log shows which node served each request.
- **Fixed: llama.cpp runtime installs on Linux.** Installing or updating the runtime now keeps the archive's symlinks (versioned shared libraries) and file permissions, so `llama-server` starts after an install or update from the web UI, the desktop app or the one-line installer.
- **New logo.** A constellation mark (Enif, the bright star at the nose of Pegasus, joined to two neighbouring stars) across the desktop app, web UI, installer and website.
- The dashboard shows waiting requests only while the queue is not empty, and models that finish their requests before a swap are marked "Finishing".
- **New: web management UI.** `enif serve` (and the desktop app's gateway) serves a browser UI on the same port as the API: dashboard with VRAM slots, request queue, throughput and live requests; model library, Hugging Face discovery and downloads; hardware, runtime install and the load preset studio; playground; settings; users and API keys. Dark and light themes.
- **New: accounts, single sign-on and API keys.** Local accounts (Argon2id), OpenID Connect sign-in for GitLab, Keycloak, Authentik, Entra ID, Google and others, with group-to-role mapping; identity headers from a trusted reverse proxy; viewer/operator/admin roles; named API keys scoped to inference only or a management role. First-run setup works locally or with a one-time token from the server log.
- **Changed: management routes now require credentials.** Once the first account exists, `/enif/*` (used by `enif ps/load/unload`) requires an account or API key; pass `--api-key` or set `ENIF_API_KEY`. Before that, only clients on the same machine can manage the server. Configured inference API keys now also apply to local clients.
- **New: smart request queue.** Requests for a model that doesn't fit next to the loaded ones wait while Enif swaps models (VRAM-aware by default): busy models finish their running requests before they're unloaded, waiting requests for a model run in the same load, concurrent requests share one load, and the oldest request decides the next swap. Queue timeout (`503` + `Retry-After`) and length limit (`429`) are configurable.
- **New: Linux server installation.** One-line installer (`install.sh`) for a per-user or machine-wide install with a systemd service, `enif service install|uninstall|status`, headless Linux server archives for x86_64 and aarch64, and Docker images (`cuda`, `cpu`) with a compose example. New CLI commands: `enif user`, `enif apikey`, `enif health`.
- **Fixed: model processes no longer outlive Enif.** If Enif crashes or is killed, its `llama-server` processes stop with it instead of holding VRAM (Windows job object, Linux parent-death signal).
- **Changed: dependencies updated to their latest versions**, including fixes for known `zip` and `tar` extraction vulnerabilities used by the runtime installer.
- `enif serve` writes daily rotated log files to `<data dir>/logs` and stops cleanly on `SIGTERM`. `ENIF_HOME` keeps all data in one directory for service and container installs.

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
