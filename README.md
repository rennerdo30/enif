<p align="center"><img src="assets/logo.svg" width="96" height="96" alt="Enif logo"></p>

# Enif

A fast, server-first, cross-platform desktop app, web UI and CLI in Rust for hosting and managing local AI models on top of `llama.cpp`.

Enif focuses on **local OpenAI-compatible model hosting**—multi-model VRAM slots, a model-swap request queue, live request/token telemetry, JIT auto-loading, idle VRAM eviction, GGUF management, and oversized Mixture-of-Experts (MoE) offloading—without turning into a bloated chat wrapper. Run it on your desktop, or on headless GPU servers managed from the browser with accounts and single sign-on, and spread requests across several of them in cluster mode. Website: **[rennerdo30.github.io/enif](https://rennerdo30.github.io/enif/)**.

![Enif desktop app, Local Server: GPU memory, loaded models, throughput, first-token latency and queue at a glance, models in memory, connection snippets and live requests](docs/images/server.webp)

![Enif web UI on a headless server: endpoint, loaded models with GPU memory, throughput and live requests](docs/images/web.webp)

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/images/cluster-light.webp">
  <img src="docs/images/cluster.webp" alt="Enif web UI, Cluster page: this server and two worker nodes with three RTX 3090 GPUs each, GPU memory, loaded models, running and queued requests and ping">
</picture>

> **Status: public beta ([Releases](https://github.com/rennerdo30/enif/releases)).**
> Ships a Windows installer & portable zip, macOS (`aarch64`) and Linux (`x86_64`) archives, headless Linux server builds (`x86_64`, `aarch64`) with a one-line installer, and Docker images. No cloud accounts, zero telemetry, MIT licensed.

## What Enif does

| | |
|---|---|
| ![Models Library: installed GGUFs with MoE badges, VRAM fit gauges and one-click load/unload](docs/images/models.webp) | ![Hardware & Runtime: GPU/CPU telemetry, one-click llama.cpp backend install and Load Preset Studio with MoE offload and VRAM budget](docs/images/hardware.webp) |
| **Models Library** scans your local GGUF folders (grouping multi-part shards and `mmproj` vision projectors automatically), detects MoE expert layouts, and shows live GPU fit before you load. | **Hardware & Preset Studio** detects NVIDIA CUDA, AMD Vulkan/ROCm, Apple Metal and CPU hardware, installs official `llama.cpp` binaries in one click, and tunes context, KV quant and MoE offloading with a live VRAM budget bar. |
| ![Discover: Hugging Face Hub GGUF search with per-quantization GPU fit estimates](docs/images/discover.webp) | ![Light theme: Local Server view in light mode](docs/images/server-light.webp) |
| **Hugging Face Hub** discovery compares quantizations against your GPU VRAM before downloading, with resumable transfers and SHA-256 verification. | **Dark & Light themes** with native window chrome, a lightweight **Playground** tab for quick endpoint sanity checks, and full CLI parity via `enif`. |

Also: a **browser management UI** with the same views for headless servers; OpenAI-compatible `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` plus `/v1/responses` and `/v1/messages` compatibility shims; named, scoped API keys; CORS toggle; LAN (`0.0.0.0`) or localhost binding; curl / Python / TypeScript snippets ready to copy; and verified in-app updates against `SHA256SUMS.txt` on Windows.

## Install

- **Linux server (one line):** `curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sudo sh -s -- --system` installs the headless server as a systemd service with the web UI on port 1234 and downloads the right llama.cpp build for your GPU. Drop `sudo` and `--system` to install for your user only. See [Installation](docs/installation.md).
- **Docker:** `docker run -d --gpus all -p 1234:1234 -v enif-data:/var/lib/enif ghcr.io/rennerdo30/enif:<version>-cuda` (or `-cpu`; the `cuda`, `cpu` and `latest` tags follow stable releases only); see [Docker](docs/installation.md#docker).
- **Windows:** download `enif-<version>-setup.exe` (per-user install, no admin rights required, keeps itself up to date) or `enif-<version>-windows-x64.zip` (portable) from [Releases](https://github.com/rennerdo30/enif/releases).
- **macOS (Apple Silicon) & Linux (x64):** download the matching `.tar.gz` archive from [Releases](https://github.com/rennerdo30/enif/releases) (contains both `enif-gui` and the `enif` CLI).
- Every release ships with `SHA256SUMS.txt` covering every binary archive.

## Features

- **Server-first gateway:** One-click OpenAI-compatible HTTP server (`http://127.0.0.1:1234/v1` by default) with live TTFT, completion token/s throughput sparkline, request/response inspector, JIT model loading on incoming API requests, and configurable idle VRAM unload. Works as an OpenAI connection in Open WebUI and any OpenAI SDK.
- **Smart request queue:** When a requested model doesn't fit next to the loaded ones (slot count and estimated VRAM), requests wait instead of failing. Busy models finish their running requests before they're swapped out, every request waiting for a model runs in the same load, concurrent requests share one load, and the oldest request decides the next swap so no model starves.
- **Cluster mode for several GPU servers:** One Enif server load-balances `/v1` across others. Each request goes to the server that already has the model loaded or can load it with the least waiting; a busy model gets a second copy on a server with free GPU memory, failed servers are skipped, and `/v1/models` lists every server's models. Add nodes and watch their GPUs, loaded models and requests on the web UI's Cluster page ([guide](docs/cluster.md)).
- **Providers and routing presets:** Use OpenAI-compatible, Anthropic and Gemini APIs next to your local models, and define model names such as `coder` that try local models first and fall back to the cloud, with rules for long prompts, tools, images and reasoning. Streams, tools and usage are translated between protocols, and `/v1/messages` serves coding agents that speak the Anthropic API ([guide](docs/providers-and-routing.md)).
- **Usage statistics:** Requests, tokens, prompt cache hits, latency percentiles, generation and prefill speed, failures and cost over up to 90 days, by model, client, server and preset.
- **Web UI and multi-user access:** Manage a headless server from the browser: dashboard, cluster nodes, models, Hugging Face downloads, runtime install, load presets, playground, settings. Local accounts, OpenID Connect single sign-on (GitLab, Keycloak, Authentik, Entra ID, Google) with group-to-role mapping, reverse-proxy authentication, viewer/operator/admin roles and scoped API keys.
- **Hardware-native runtimes:** Auto-detects discrete & integrated GPUs, live VRAM/RAM usage, and installs the matching official `llama.cpp` prebuilt binary (CUDA, Vulkan, ROCm, Metal, CPU) or lets you point to any custom `llama-server` executable.
- **Oversized MoE hosting:** Parses GGUF Mixture-of-Experts metadata (`expert_count`, `expert_used_count`, `expert_feed_forward_length`, `leading_dense_block_count`, `attention.{key,value}_length`) to automatically configure `-ncmoe` / `-cmoe`, `--moe-cache-mib`, `--moe-cache-cpu-share`, and `LLAMA_MOE_CACHE_DIRECT_IO` NVMe streaming when a model exceeds VRAM or host RAM.
- **Zero lock-in GGUF library:** Link any existing folder of `.gguf` files, import individual files, or pull straight from Hugging Face Hub with pre-download VRAM fit estimates and SHA-256 verification.
- **CLI parity:** Run headless servers, inspect hardware, search/pull models, manage loaded slots, accounts, API keys and the background service (systemd or launchd) from any terminal with `enif`.

## Documentation

The full documentation is in [`docs/`](docs/README.md): [getting started](docs/getting-started.md), [concepts](docs/concepts.md), guides for [models](docs/models.md), [load presets and auto-tune](docs/presets.md), [large MoE models](docs/moe.md), [scheduling](docs/scheduling.md), [clients](docs/clients.md), [providers and routing](docs/providers-and-routing.md), [cluster](docs/cluster.md), [security](docs/security.md) and [operations](docs/operations.md), plus references for the [CLI](docs/cli.md), [`config.toml`](docs/configuration.md) and the [HTTP API](docs/api.md).

## CLI Quick Reference

```bash
# Inspect GPUs, VRAM, RAM and recommended backend
enif hw

# Install or check the managed llama.cpp runtime
enif runtime install
enif runtime status

# Search and download GGUF models from Hugging Face Hub
enif search "Qwen3-Coder"
enif pull bartowski/Qwen2.5-Coder-14B-Instruct-GGUF --quant Q4_K_M

# List local GGUFs with parsed parameter counts and GPU fit
enif ls

# Start the OpenAI-compatible HTTP server
enif serve --host 127.0.0.1 --port 1234

# Load / unload models against a running Enif server (with optional MoE flags)
enif load unsloth/Qwen4-35B-A3B-UD-IQ1_S --ctx 16384 --moe-offload auto
enif load gpt-oss-120b-Q4_K_M --moe-offload all-cpu --moe-cache-mib 4096 --moe-direct-io on
enif ps
enif unload --all

# Measure load settings for a model and save the fastest
enif tune qwen3-30b --apply best

# Accounts, API keys and the systemd service (Linux)
enif user add admin --role admin
enif apikey create open-webui --scope inference
enif service install --host 0.0.0.0 --port 1234
enif --server-url http://gpu-server:1234 --api-key enif_… ps
```

## Benchmarks: Oversized MoE Models on a 16 GiB GPU

All three models below **exceed 16 GiB VRAM** (spanning **1.24× to 3.65× VRAM** and pushing past free host RAM into NVMe Direct I/O). Measured on **AMD Radeon RX 9070 XT (16 GiB, `Vulkan0`) + AMD Ryzen 9 9950X3D2 + 64 GiB DDR5** with `llama.cpp b13070` (`-fa on -c 4096 --temp 0 --seed 42`, single stream).

![Oversized MoE Inference Benchmarks on a 16 GiB GPU](docs/benchmarks/moe-oversized-comparison.svg)

![Static Layer Pinning (-ncmoe) Scaling on Qwen4-35B-A3B](docs/benchmarks/moe-ncmoe-scaling.svg)

<details>
<summary>Full benchmark tables</summary>

#### 1. `Qwen4-35B-A3B` (`UD-IQ1_S` · **19.8 GiB** · 1.24× VRAM · 41L · 256×8 MoE)

| Strategy | Load | Prefill (`pp`) | Decode (`tg`) |
|---|---:|---:|---:|
| Naive layer offload (`-ngl 26`) | 3.0 s | 90.82 tok/s | 41.53 tok/s |
| `-cmoe` (cache `0`) | 1.5 s | 48.37 tok/s | 37.20 tok/s |
| `-cmoe` + `--moe-cache-mib 10240` | 2.5 s | 47.44 tok/s | 33.08 tok/s |
| `-cmoe` + `--moe-cache-mib 10240` + `DIRECT_IO=1` | 2.6 s | 47.50 tok/s | 24.45 tok/s |
| `-ncmoe 20` (cache `0`, 21L GPU) | 2.9 s | 90.03 tok/s | 56.63 tok/s |
| `-ncmoe 16` (cache `0`, 25L GPU) | 3.1 s | 109.26 tok/s | 62.01 tok/s |
| **`-ncmoe 14` + `--moe-cache-mib 1024` (27L GPU)** | **3.4 s** | **126.94 tok/s** | **65.16 tok/s** |

#### 2. `Qwen3-Coder-Next` (`Q4_K_M` · **45.2 GiB** · 2.82× VRAM · 48L · 512×10 MoE)

| Strategy | Load | Prefill (`pp`) | Decode (`tg`) |
|---|---:|---:|---:|
| Naive layer offload (`-ngl 12`) | 65.8 s | 1.66 tok/s | 6.29 tok/s |
| `-cmoe` (cache `0`) | 41.4 s | 1.89 tok/s | 8.04 tok/s |
| `-cmoe` + `--moe-cache-mib 4096` | 48.8 s | 2.64 tok/s | 1.59 tok/s |
| `-ncmoe 37` + `--moe-cache-mib 1024` | 67.7 s | **3.22 tok/s** | 1.21 tok/s |
| **`-ncmoe 36` (cache `0`, 12L GPU)** | **68.4 s** | 1.62 tok/s | **8.44 tok/s** |

#### 3. `gpt-oss-120b` (`Q4_K_M` · **58.5 GiB** · 3.65× VRAM · 36L · 128×4 MoE · >free RAM)

| Strategy | Load | Prefill (`pp`) | Decode (`tg`) |
|---|---:|---:|---:|
| **Naive layer offload (`-ngl 7`)** | 104.3 s | 0.88 tok/s | **3.89 tok/s** |
| `-ncmoe 30` (cache `0`, 6L GPU) | 84.5 s | 0.89 tok/s | 2.22 tok/s |
| `-cmoe` + `--moe-cache-mib 4096` (`DIRECT_IO=0`, mmap) | 86.3 s | 0.79 tok/s | 1.76 tok/s |
| `-cmoe` (cache `0`) | 81.2 s | 0.74 tok/s | 1.45 tok/s |
| `-cmoe` + `--moe-cache-mib 4096` (`DIRECT_IO=1`, NVMe) | **80.9 s** | **1.32 tok/s** | 1.21 tok/s |

</details>

### Key Takeaways (Why Enif's `Auto` Planner Works This Way)

- **Pinning whole MoE layers statically (`-ncmoe`) dominates when experts fit in RAM:** Keeping 25–27 layers of `Qwen4-35B-A3B` in 16 GiB VRAM reaches **65.2 tok/s** (**+57% decode / +40% prefill** over naive `-ngl 26`). On 45.2 GiB `Qwen3-Coder-Next`, `-ncmoe 36` hits **8.44 tok/s** (**+34%** over naive `-ngl 12`).
- **Avoid tiny VRAM expert caches on 256–512 expert models:** On `Qwen3-Coder-Next` (512×10 experts), a 1–4 GiB GPU cache holds too small a slice of active experts—decode drops from **8.44 → 1.21 tok/s** due to per-token cache-miss uploads, whereas evaluating offloaded layers directly on the CPU (`--moe-cache-mib 0`) avoids thrashing. Enif's `Auto` mode defaults to static `-ncmoe` (`cache 0`) for RAM-resident MoEs and reserves `--moe-cache-mib` for explicit tuning or full `-cmoe` NVMe streaming.
- **Direct I/O vs mmap when models spill past RAM:** On 58.5 GiB `gpt-oss-120b` (>free RAM), `LLAMA_MOE_CACHE_DIRECT_IO=1` speeds up parallel prefill by **+67%** (`1.32` vs `0.79 tok/s`), while `mmap` (`DIRECT_IO=0`) keeps hot pages in OS RAM for **+45%** faster decode (`1.76` vs `1.21 tok/s`). Both modes are one click away in Enif's Load Preset Studio and `enif load --moe-direct-io`.

## Workspace Layout

| Crate | Purpose |
|---|---|
| [`crates/enif-core`](crates/enif-core) | Config persistence, GGUF v2/v3 header & MoE metadata parser, local model scanner, VRAM fit & MoE auto-planner. |
| [`crates/enif-hw`](crates/enif-hw) | Cross-platform CPU, RAM and GPU/VRAM hardware telemetry and backend recommendation. |
| [`crates/enif-hf`](crates/enif-hf) | Hugging Face Hub GGUF repository search, shard grouping, and resumable SHA-256 verified downloads. |
| [`crates/enif-runtime`](crates/enif-runtime) | `llama-server` process manager, VRAM-aware request scheduler and model-swap queue, idle reaper, launch arg/env builder, and official release installer. |
| [`crates/enif-server`](crates/enif-server) | Axum OpenAI-compatible gateway (`/v1/*`), management REST API + event stream, authentication (accounts, OIDC, API keys), shared controller, and the embedded web UI. |
| [`crates/enif-update`](crates/enif-update) | GitHub Releases discovery, SemVer channel selection, and `SHA256SUMS.txt` verification. |
| [`crates/enif-cli`](crates/enif-cli) | Headless `enif` CLI (`serve`, `ls`, `ps`, `load`, `unload`, `search`, `pull`, `hw`, `runtime`, `user`, `apikey`, `service`, `health`). |
| [`web`](web) | Browser management UI (React, Vite, TypeScript, Tailwind), built into the binaries. |
| [`crates/enif-gui`](crates/enif-gui) | Native desktop UI (`eframe`/`egui`) with custom dark/light design system, telemetry widgets, and offscreen screenshot harness. |

## Build and Run

Requires the Rust toolchain pinned in [`rust-toolchain.toml`](rust-toolchain.toml) and Node.js 26 for the web UI.

```bash
# Web UI (embedded at compile time; without it the server shows a "not built" page)
cd web && npm ci && npm run build && cd ..

# Desktop GUI
cargo run -p enif-gui --release

# Headless CLI server
cargo run -p enif-cli --release -- serve
```

Or use the included helper scripts:
- **Windows:** `scripts\run.bat --release` or `.\scripts\run.ps1 -Release`
- **Linux / macOS:** `./scripts/run.sh --release`

While working on the web UI, `npm run dev` in `web/` serves it with hot reload and proxies the API to a running `enif serve` on port 1234.

Copy `.cargo/config.example.toml` to `.cargo/config.toml` (gitignored) to customize local target directories or shared `sccache`.

## License

Licensed under the [MIT License](LICENSE).
