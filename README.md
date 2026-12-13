# Enif

A fast, server-first, cross-platform desktop UI and CLI in Rust for hosting and managing local AI models.

- **Server-first:** One-click local OpenAI-compatible HTTP API (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, plus `/v1/responses` and `/v1/messages` shims) with live request/token telemetry, multi-model slots, JIT auto-load, and idle VRAM eviction.
- **Hardware-native:** Cross-platform support for Windows, Linux, and macOS with NVIDIA (CUDA), AMD (Vulkan/ROCm), Apple Silicon (Metal), and CPU inference backends.
- **Oversized MoE hosting:** Parses GGUF Mixture-of-Experts metadata (`expert_count`, `expert_used_count`, `expert_feed_forward_length`, `leading_dense_block_count`) to automatically configure `-ncmoe` / `-cmoe`, `--moe-cache-mib`, `--moe-cache-cpu-share`, and `LLAMA_MOE_CACHE_DIRECT_IO` NVMe streaming when models exceed VRAM or RAM.
- **Model management:** Integrated Hugging Face Hub GGUF discovery with pre-download VRAM fit estimates, resumable downloads with SHA256 verification, and manual local `.gguf` import.
- **Lightweight test playground:** Secondary scratchpad tab for sanity-checking loaded models without cluttering the hosting workflow.

## Benchmarks: Oversized MoE Models on a 16 GiB GPU

All three models below **exceed 16 GiB VRAM** (spanning **1.24× to 3.65× VRAM** and pushing past free host RAM into NVMe Direct I/O). Measured on **AMD Radeon RX 9070 XT (16 GiB, `Vulkan0`) + AMD Ryzen 9 9950X3D2 + 64 GiB DDR5** with `llama.cpp b13070` (`-fa on -c 4096 --temp 0 --seed 42`, single stream).

![Oversized MoE Inference Benchmarks on a 16 GiB GPU](docs/benchmarks/moe-oversized-comparison.svg)

![Static Layer Pinning (-ncmoe) Scaling on Qwen4-35B-A3B](docs/benchmarks/moe-ncmoe-scaling.svg)

### Summary Results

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

### Key Takeaways (Why Enif's `Auto` Planner Works This Way)

- **Pinning whole MoE layers statically (`-ncmoe`) dominates when experts fit in RAM:** Keeping 25–27 layers of `Qwen4-35B-A3B` in 16 GiB VRAM reaches **65.2 tok/s** (**+57% decode / +40% prefill** over naive `-ngl 26`). On 45.2 GiB `Qwen3-Coder-Next`, `-ncmoe 36` hits **8.44 tok/s** (**+34%** over naive `-ngl 12`).
- **Avoid tiny VRAM expert caches on 256–512 expert models:** On `Qwen3-Coder-Next` (512×10 experts), a 1–4 GiB GPU cache holds too small a slice of active experts—decode drops from **8.44 → 1.21 tok/s** due to per-token cache-miss uploads, whereas evaluating offloaded layers directly on the CPU (`--moe-cache-mib 0`) avoids thrashing. Enif's `Auto` mode defaults to static `-ncmoe` (`cache 0`) for RAM-resident MoEs and reserves `--moe-cache-mib` for explicit tuning or full `-cmoe` NVMe streaming.
- **Direct I/O vs mmap when models spill past RAM:** On 58.5 GiB `gpt-oss-120b` (>free RAM), `LLAMA_MOE_CACHE_DIRECT_IO=1` speeds up parallel prefill by **+67%** (`1.32` vs `0.79 tok/s`), while `mmap` (`DIRECT_IO=0`) keeps hot pages in OS RAM for **+45%** faster decode (`1.76` vs `1.21 tok/s`). Both modes are one click away in Enif's Load Preset Studio and `enif load --moe-direct-io`.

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
