# Enif — Technical Specification

**Enif** is a cross-platform (Windows, Linux, macOS), server-first desktop UI and CLI in Rust for hosting and managing local AI models. Its primary purpose is clean, dependable local OpenAI-compatible model serving with live hardware/request telemetry, GGUF library management, and Hugging Face Hub discovery — bringing back the focused hosting experience of classic local inference servers without chat-first bloat.

---

## 1. Design Principles

1. **Server-first, not chat-first:** The home view is the Local Server & Loaded Models control center. A compact Playground tab exists strictly as a secondary sanity-check utility.
2. **Zero lock-in:** Models live as standard `.gguf` files in any user-configured directory (plus manual import and recursive folder scanning). Configs are plain TOML/JSON in standard OS config paths.
3. **Cross-platform native hardware support:** NVIDIA (CUDA), AMD (Vulkan & ROCm), Apple Silicon (Metal), and CPU fallback across Windows, Linux, and macOS without requiring users to compile C++/CUDA toolchains locally.
4. **1-second information hierarchy:** Server status, endpoint URL, live GPU VRAM / system RAM utilization, loaded model slots, and live request metrics (TTFT, tok/s, status) are readable at a glance with zero truncation.
5. **Public-ready & permissively licensed:** MIT license, permissive dependencies only (enforced via `deny.toml`), no bundled proprietary fonts, no third-party brand strings or assets.

---

## 2. Crate Architecture

```
enif/
├── crates/
│   ├── enif-core      # Config, load presets, pure-Rust GGUF v2/v3 parser, local scanner, VRAM fit estimator
│   ├── enif-hw        # Cross-platform GPU/VRAM/RAM/CPU detection & live telemetry
│   ├── enif-hf        # Hugging Face Hub search, GGUF file listing, resumable SHA256 downloader
│   ├── enif-runtime   # InferenceBackend trait, llama.cpp installer, multi-slot supervisor, request scheduler
│   ├── enif-onnx      # Managed dynamic ONNX Runtime engine (CPU/CUDA/CoreML/DirectML, per-family front ends, child server)
│   ├── enif-server    # Gateway (/v1), management API (/api), auth, shared Controller, embedded web UI
│   ├── enif-cli       # `enif` CLI (serve, load, unload, ps, ls, pull, hw, runtime, user, apikey, service)
│   └── enif-gui       # Cross-platform desktop UI (eframe/egui) + headless screenshot harness
├── web/               # Browser management UI (React/Vite/TypeScript/Tailwind), embedded via rust-embed
├── install.sh         # One-line Linux/macOS installer (user or systemd system install)
├── Dockerfile         # `cuda` / `rocm` / `cpu` / `runpod-serverless` server images
├── deploy/            # RunPod, Vast.ai, Modal, and Lambda Labs deployment templates
└── docs/
    ├── SPEC.md
    └── README.md      # Documentation index (installation, guides, CLI, configuration and API reference)
```

### Dependency Flow
- `enif-core`: zero runtime/UI dependencies (`serde`, `toml`, `thiserror`, `chrono`, `walkdir`, `directories`).
- `enif-hw`: depends on `enif-core`, `sysinfo`, and OS-native APIs (Windows DXGI via `windows`, Linux sysfs/`nvidia-smi`, macOS `sysctl`).
- `enif-hf`: depends on `enif-core`, `reqwest` (rustls), `tokio`, `sha2`, `futures-util`.
- `enif-runtime`: depends on `enif-core`, `enif-hw`, `tokio`, `reqwest`, `zip`/`flate2`/`tar` (for official runtime archives).
- `enif-server`: depends on `enif-core`, `enif-hw`, `enif-hf`, `enif-runtime`, `axum`, `tower-http`, `reqwest`, `tokio`, `tokio-stream`, `bytes`, `argon2`, `sha2`, `base64`, `getrandom`, `rust-embed`.
- `enif-cli`: depends on `enif-core`, `enif-hw`, `enif-hf`, `enif-runtime`, `enif-server`, `clap`.
- `enif-gui`: depends on `enif-core`, `enif-hw`, `enif-hf`, `enif-runtime`, `enif-server`, `eframe` (0.38, `default-features = false`, OS fonts). Its backend thread drives the same `enif_server::Controller` as `enif serve`.

---

## 3. Runtime & Hardware Strategy

### Managed `llama.cpp` Runtime behind `InferenceBackend`
Rather than statically linking a single GPU SDK (which breaks cross-vendor portability and forces massive CUDA/ROCm build toolchains), Enif defines a clean async `InferenceBackend` trait implemented by `LlamaServerBackend`:

- **Why `llama-server` per slot?**
  - **Fault & VRAM isolation:** Each loaded model runs in its own supervised `llama-server` process on a loopback ephemeral port. Unloading a model terminates the process and guarantees 100% VRAM reclamation immediately across CUDA, Vulkan, ROCm, and Metal.
  - **Multi-model slots:** Multiple models (e.g., an LLM + an embedding model) can remain loaded simultaneously with independent `LoadPreset` settings (`n_gpu_layers`, `n_ctx`, Flash Attention, KV cache quantization `f16`/`q8_0`/`q4_0`, batch/ubatch, threads, `mmap`/`mlock`, RoPE scaling, multi-GPU split).
  - **Prebuilt official binaries:** `enif-runtime` discovers existing `llama-server` binaries (managed directory, `PATH`, or user override) and can download official `ggml-org/llama.cpp` release builds matching the detected OS + accelerator:
    - Windows: CUDA 12.x (`cuda`), Vulkan (`vulkan` — works on AMD RDNA, Intel Arc, NVIDIA), CPU (`avx2`)
    - Linux: CUDA, Vulkan, ROCm (`hip`/`rocm`), CPU
    - macOS: Metal (`arm64` Apple Silicon), CPU (`x86_64`)

### Hardware Detection & Live Telemetry (`enif-hw`)
- **Windows:** DXGI (`IDXGIFactory4` / `IDXGIAdapter3::QueryVideoMemoryInfo`) returns true 64-bit dedicated VRAM capacity and live usage/budget across AMD, NVIDIA, and Intel (avoiding the 4 GiB `uint32` overflow of WMI `Win32_VideoController`). Optionally augments NVIDIA cards with `nvidia-smi` utilization/temperature.
- **Linux:** Reads `/sys/class/drm/card*/device/mem_info_vram_{total,used}` for AMD/DRM GPUs and `nvidia-smi` for NVIDIA GPUs.
- **macOS:** Queries `sysctl` (`hw.memsize`, `machdep.cpu.brand_string`) and computes Apple Silicon unified memory GPU budget (~75% of RAM).

### Pure-Rust GGUF Metadata & VRAM Fit (`enif-core`)
- Parses GGUF v2 and v3 headers directly in pure Rust without loading tensor weights: extracts `general.architecture`, `general.name`, `general.file_type`, parameter count (or estimates from tensor metadata), block/layer count (`*.block_count`), attention heads (`*.attention.head_count`, `head_count_kv`), embedding length (`*.embedding_length`), context length (`*.context_length`), and multimodal projector/vision hints.
- Computes pre-download and pre-load VRAM estimates:
  - `weights_bytes` (file size or split-shard total)
  - `kv_cache_bytes = 2 * n_layers * n_ctx * n_kv_heads * head_dim * kv_dtype_bytes`
  - `overhead_bytes` (compute buffer + CUDA/Vulkan runtime reserve)
  - Classifies fit against detected GPU free/total VRAM: **Full GPU**, **Partial Offload** (with recommended GPU layers), or **Too Large**.

### Managed ONNX Runtime engine (`enif-onnx`): status
An ONNX file contains only the network. Its tokenizer/text front end, input and output names, companion models (vocoder, encoder/decoder) and generation loop all differ per model family, and the file carries no standard description of them. The engine is therefore built as **one shared dynamically loaded runtime plus one adapter per family**, not as a generic "load any `.onnx`" loader.

**Implemented (shared runtime):**
- Managed dynamic ONNX Runtime (`ort` `load-dynamic` + `cuda`, `coreml`, `directml` execution providers). Official `microsoft/onnxruntime` shared-library releases (CPU, CUDA 12/13, Apple Silicon CoreML) are installed, verified (`enif onnx-serve --ort-lib <lib> --check`), updated, and rolled back from **Hardware & Runtime** or `enif runtime install --engine onnx` (or via `custom_onnx_runtime_path` / `ORT_DYLIB_PATH`).
- One child process per loaded model (`enif onnx-serve --ort-lib <lib> --device <cpu|cuda[:id]|coreml|directml>`), so the scheduler loads, health-checks (`/health`), logs, idle-unloads, pins (**Always ready**) and stops it like `llama-server`, `whisper-server` and `sd-server`.
- Family-aware CPU/GPU scheduling: tiny speech families (`TinyVocaGerman`, `TinyVocaEnglish`) always run on CPU (0 VRAM, 0 GPU slots, never evicting LLMs). GPU-capable families (`Kokoro`, `ParakeetTdt`) run on GPU when a CUDA/CoreML ONNX Runtime is installed and `gpu_layers != Some(0)` (estimating VRAM and counting toward GPU slots), or on CPU with 0 VRAM / 0 GPU slots when forced to CPU or on a CPU-only runtime.
- Family detection from the JSON description next to the model, with companion pairing in the scanner and in Hugging Face downloads (`enif pull`, Discover); companions are never listed as models.
- `/v1/audio/speech` (and `/tts`), OpenAI voice-name mapping, `speed`, sentence splitting at the model's token limit, `wav` and raw `pcm` output, `/props` with voices, sample rate and languages.
- Desktop and web UI: engine install/update/rollback card, backend/version display, CPU/GPU fit badges, preset controls (including GPU offload toggle for GPU-capable families), and Playground voice picker.

**Implemented (families & internal neural helpers):**
- `TinyVocaGerman`: `apptor-tiny-tts` and the Austrian-accent `apptor-tiny-tts-at` (accent input). Rust port of the German front end (numbers, dates, times, money, formulas, abbreviations, loan-word list), letter-to-sound ONNX model, tokenizer and optional Vocos vocoder. Tokens match the Python reference on the golden test set.
- `TinyVocaEnglish`: `n4ze3m/tiny-voca`. Pure-Rust port of the Apache-2.0 `dizione` English phonemizer (text normalization, CMUdict-derived lexicon, morphology, homograph classifier, Viterbi aligner, and pure-Rust neural G2P loaded from `g2p.npz`) plus sentence splitting and peak limiting. Tokens match the Python reference 100% on the golden test set.
- `Kokoro`: `onnx-community/Kokoro-82M-v1.0-ONNX` (Apache-2.0, GPU-capable). Pure-Rust ARPABET/narrow-IPA → Kokoro Misaki IPA converter reusing `dizione` (zero GPL eSpeak), lazy-cached `voices/*.bin` style tables, 510-token sentence chunking, and OpenAI voice aliases (`nova` → `af_nova`, `onyx` → `am_onyx`, `marin` → `af_heart`, etc.).
- `ParakeetTdt`: `istupakov/parakeet-tdt-0.6b-v2-onnx` and `v3-onnx` (CC-BY-4.0, GPU-capable, 16 kHz STT). Serves `/v1/audio/transcriptions`, `/v1/audio/translations`, and `/inference` with WAV/PCM decoding, silence-aware chunking, NeMo `nemo128.onnx` preprocessor, FastConformer encoder, TDT duration-aware greedy decoder, SentencePiece detokenization, and `json`/`text`/`verbose_json`/`srt`/`vtt` output.
- **Silero VAD (`crates/enif-onnx/src/vad.rs`):** MIT-licensed `snakers4/silero-vad` `v6.3` (~2 MB, SHA-256 verified), auto-fetched with ONNX Runtime and wired into `/v1/realtime` (`Vad::with_silero`) with OpenAI `turn_detection.threshold` hysteresis and automatic fallback to the RMS energy gate.

**Implemented extensions:**
- **DirectML on Windows:** Installs `microsoft.ml.onnxruntime.directml` (NuGet, `win-x64` / `win-arm64`) with side-by-side `onnxruntime.dll` + `DirectML.dll` and `--device directml` probe.
- **Compressed audio STT:** Pure-Rust `symphonia` decoding for `mp3`, `flac`, `ogg`/`vorbis`, `m4a`/`mp4`, `aac`, `webm`/`mkv`, and `alac` in Parakeet-TDT (2-hour cap), plus `X-Audio-Duration` header telemetry.
- **Audio output & resampling:** Pure-Rust **FLAC** (`flacenc`), **MP3** (`audio2mp3-core`), and **Ogg Opus** (`rusty-opus` + `ogg`) encoding with Lanczos-3 windowed-sinc resampling, optional `ffmpeg` CLI transcoding for **AAC** (WAV fallback when absent), and sentence-by-sentence chunked streaming (`stream_format: "sse"` and `"audio"`).
- **Kokoro languages & voice blending:** Pure-Rust phonemizers cover American English (`dizione` → Misaki IPA), British English (`en-GB`), Spanish (`es`), Italian (`it`), Brazilian Portuguese (`pt-BR`), and French (`fr`) with number/decimal/percent verbalization, weighted voice blending (`af_heart+af_bella` or `0.6*af_heart+0.4*af_bella`), and zero GPL/eSpeak dependencies.
- **Remaining:** Japanese/Mandarin/Hindi (`j*`/`z*`/`h*`) Kokoro phonemizers emit a warning and fall back to English; Linux ROCm/MIGraphX EP and ONNX embedding/reranker adapters are not yet implemented.

### MLX engine on Apple Silicon (status)
**Implemented.** On Apple Silicon macOS, Enif runs native MLX model directories (`config.json` + MLX-quantized `.safetensors`, distinguished from Stable Diffusion checkpoints in the scanner) via `ModelEngine::Mlx` and `MlxServerBackend`:

- **Shared managed environment:** Uses the `uv`-managed Python environment (`mlx-lm`) installed via `enif convert install mlx` (or `custom_mlx_python_path`), shared with `Safetensors → MLX` conversion.
- **Supervised child process:** Launches one `mlx_lm.server` process per loaded model on a loopback port with `HF_HUB_OFFLINE=1` (preventing unintended Hub fetches), health-checks `GET /health`, captures logs, and proxies `/v1` requests while rewriting the outgoing model field to `"default_model"` so symlinked paths and client IDs never trigger accidental reloads.
- **Shared unified-memory discipline:** Calls `mx.set_cache_limit(...)` when `mlx_cache_limit_mib` is configured (avoiding the deprecated `mx.metal.set_cache_limit`), plans memory against the shared Metal budget alongside `llama.cpp` and ONNX models, and passes `--kv-bits` when `mlx_kv_bits` is set; the launcher tries a quantized cache once per loaded model and turns the setting off if the model cannot use it (note: `--kv-bits` disables continuous batching in `mlx_lm.server`).
- **Multi-Mac distributed execution:** When `mlx_distributed.enabled` is set, launches `mlx.launch` across multiple Apple Silicon Macs with backend `ring`, `jaccl`, `jaccl-ring`, or `mpi` (`hosts` IP list or RDMA `hostfile`) and either `pipeline` (`--pipeline`) or `tensor` parallelism.

---

## 4. OpenAI-Compatible API Gateway (`enif-server`)

The `axum` server is the single entry point for all local/LAN clients (`http://127.0.0.1:1234/v1` by default):

| Endpoint | Behavior |
|---|---|
| `GET /v1/models` | Lists loaded models (plus JIT-loadable local models when JIT is enabled) |
| `POST /v1/chat/completions` | Routes by `model` field; supports SSE streaming, tool/function calls, JSON schema `response_format`, multimodal content; extracts TTFT, tok/s, and token counts |
| `POST /v1/completions` | Legacy text completions (streaming & non-streaming) |
| `POST /v1/embeddings` | Dense vector embeddings |
| `POST /v1/responses` | OpenAI Responses API compatibility shim mapped to chat completions |
| `POST /v1/messages` | Anthropic Messages API compatibility shim mapped to chat completions |
| `GET /health` | Unauthenticated liveness check |
| `GET /ping` | Unauthenticated readiness check for serverless load balancers (`204` while loading, `200` ready, `503` failed) |
| `GET /enif/status`, `GET /enif/logs` | Hardware, slots, scheduler queue, runtime; request log (viewer) |
| `POST /enif/models/load`, `POST /enif/models/unload` | Control plane endpoints for the `enif` CLI (operator) |
| `/api/*` | Management REST API and `GET /api/events` server-sent event stream for the web UI |

- **JIT Auto-Load:** Incoming inference requests referencing an unloaded local model ID trigger an automatic load using that model's saved `LoadPreset` (or default preset) when `jit_load = true`.
- **Request scheduler (`enif-runtime::Scheduler`):** Every request holds a lease on its model slot until the response (including SSE streams) ends. Requests for models that are not loaded join one FIFO queue. A model loads next to others only if `max_loaded_models` and, with `vram_aware_scheduling`, the estimated VRAM budget (95% of total VRAM) allow it; otherwise victims are chosen (idle first, then fewest waiters, then LRU). Idle victims unload immediately, busy ones drain. Requests waiting when a model finishes loading run in that load; the oldest request decides the next swap (head of line). Limits: `queue_timeout_secs` → `503` + `Retry-After`, `max_queue_length` → `429`.
- **Idle TTL Auto-Unload:** The scheduler's reaper unloads models with no in-flight or queued requests idle longer than `idle_ttl_secs` (disabled when `0`).
- **Child process lifetime:** `llama-server` processes are tied to the Enif process (Windows job object with kill-on-close, Linux `PR_SET_PDEATHSIG`), so a crash never leaves VRAM occupied.
- **Authentication & authorization (`enif-server::auth`):** Accounts in `auth.json` (Argon2id passwords), sessions via HttpOnly SameSite=Lax cookies plus a per-session CSRF token for state-changing requests, OIDC authorization code flow with PKCE (ID token claims validated, profile/groups from UserInfo), trusted reverse-proxy identity headers, roles `viewer < operator < admin`, and API keys (SHA-256 hashed, scoped `inference` or a management role). Before the first account exists only direct loopback clients may manage the server; remote first-run setup needs a one-time token logged at startup. `/v1` requires a key when `require_api_key` is set, the legacy `server.api_key` is set, or an `inference` key exists.
- **Ergonomics:** Configurable bind host (`127.0.0.1` default, opt-in `0.0.0.0` LAN), CORS (applied to `/v1` only), and a live request/response ring buffer streamed to the desktop inspector and the web UI.

---

## 5. Desktop UI Choice & Structure (`enif-gui`)

### UI Framework Rationale
Enif uses **`eframe` / `egui` (0.38)** with `default-features = false` (loading native OS fonts + system monospace font):
- Single fast-compiling native Rust binary across Windows, Linux, and macOS with zero WebView/Electron memory overhead (critical when users want maximum RAM/VRAM free for local LLMs).
- Proven across sibling repos (`ferrow`) with fast incremental builds via `sccache` and deterministic offscreen screenshot testing via `egui_kittest`.
- Immediate-mode rendering excels at live telemetry gauges (VRAM/RAM bars, tok/s stream, live request log table) with crisp custom dark-mode styling.

### Views
1. **Server (Home):** Top status strip (Start/Stop, endpoint + Copy, VRAM/RAM gauges), Server Config bar (host/port/CORS/API key/JIT/TTL + Copy `curl`/Python snippets), Loaded Model Slots panel (quick Load picker, preset badge, VRAM footprint, Unload), and Live Request Inspector (table + expandable payload/timing drawer).
2. **Models:** Local Library (scan/import `.gguf`, metadata columns, VRAM fit badge, Load / Preset buttons) + Discover on Hugging Face (search, GGUF file list with pre-download VRAM fit badge, resumable download queue with progress/pause/resume/cancel).
3. **Hardware & Runtime:** Live GPU cards + CPU/RAM metrics, `llama.cpp` runtime selector/installer (CUDA, Vulkan, ROCm, Metal, CPU), and Per-Model / Default Load Preset editor.
4. **Playground (Secondary):** Compact sanity-check scratchpad targeting any loaded slot with streaming output and tok/s readout.

### Web UI (`web/`)
The browser UI mirrors the desktop views (Server with request queue, Models with Discover/Downloads, Hardware & Runtime with the preset studio, Playground) and adds administration (Settings, Users & API keys) plus sign-in and first-run setup. It uses the desktop design tokens (dark/light), reads `/api/state` once and stays live via `/api/events`, and keeps all text in an i18n catalog (`web/src/i18n.ts`) with locale-aware number/date formatting.

---

## 6. CLI Parity (`enif-cli`)

`enif` shares the core crates and provides both direct server control and standalone execution:
- `enif serve [--host 127.0.0.1] [--port 1234] [--cors] [--api-key ...]` — run the OpenAI-compatible API server in the foreground.
- `enif ls` — list local GGUF models with size, quant, architecture, and VRAM fit.
- `enif ps` — list currently loaded model slots from the running Enif server.
- `enif load <model> [--gpu-layers N] [--ctx N]` — load a model into a slot on the running server.
- `enif unload <model|--all>` — unload a model slot and release VRAM.
- `enif pull <org/repo> [--quant Q4_K_M]` — search/download a GGUF file from Hugging Face Hub with progress and SHA256 verification.
- `enif hw` — display detected GPUs, VRAM, system RAM, and recommended inference backend.
- `enif runtime status | install [--engine llama|whisper|sd|onnx] [--backend auto|cuda|vulkan|rocm|metal|cpu]` — inspect or install managed runtime binaries.
- `enif quantize <model> ...` / `enif convert <gguf|mlx|status|stop|tools|install>` — quantize GGUFs, convert Safetensors checkpoints to GGUF or Apple Silicon MLX, and manage converter toolchains.
- `enif rpc-worker [--host HOST] [--port PORT] [--mem-mib MIB]` — run a private-network `llama.cpp` RPC worker to merge VRAM across machines.
- `enif user list|add|passwd|role|disable|remove`, `enif apikey list|create|revoke` — manage accounts and API keys offline (a running server picks up changes within seconds).
- `enif service install|uninstall|status [--user]` — systemd service on Linux.
- `enif health` — liveness probe for containers; control commands accept `--api-key` / `ENIF_API_KEY`.
