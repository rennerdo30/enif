<p align="center"><img src="assets/logo.svg" width="88" height="88" alt="Enif logo"></p>

<h1 align="center">Enif</h1>

<p align="center"><b>Your GPUs. Your models. One API.</b></p>

<p align="center">A free, open-source model server for your own hardware. Enif hosts chat, embedding, reranking, speech and image models, keeps what you need in GPU memory, swaps the rest on demand and serves everything through one OpenAI-compatible endpoint.</p>

<p align="center"><a href="https://enif.renner.dev/">Website</a> · <a href="https://github.com/rennerdo30/enif/releases">Download</a> · <a href="docs/getting-started.md">Getting started</a> · <a href="docs/README.md">Documentation</a> · <a href="CHANGELOG.md">Changelog</a></p>

<p align="center"><a href="https://enif.renner.dev/"><img src="website/assets/og.jpg" width="900" alt="The Enif website: a holographic GPU under the Pegasus constellation with the headline Your GPUs. Your models. One API."></a></p>

> **Public beta** · MIT license · No hosted account required · Windows, macOS (Apple Silicon), Linux, headless Linux (x86_64 and ARM64) and Docker

## Why Enif

- **One endpoint for every kind of model.** Chat, embeddings, reranking, speech-to-text, text-to-speech, realtime voice and image generation run on `llama.cpp`, `whisper.cpp`, `stable-diffusion.cpp`, a managed ONNX Runtime engine (CPU, CUDA, CoreML and Windows DirectML) and native Apple Silicon MLX (`mlx_lm.server` and `mlx_vlm.server`) behind OpenAI-compatible `/v1` routes. Coding agents and other Anthropic-style clients use `/v1/messages` on the same server.
- **A scheduler that shares your GPUs.** Pin Whisper, Parakeet-TDT, Kokoro-82M or an embedding model so it is always ready while larger models take turns. Tiny CPU speech models take zero VRAM and zero GPU slots. Requests wait instead of failing, the oldest request decides the next swap, and busy models finish their answers before they unload.
- **Models larger than your VRAM — or split across pods.** Mixture-of-experts models keep attention on the GPU and park experts in system RAM (a 45 GiB coding model decodes at 8.44 tok/s on a 16 GiB GPU). When a single machine is not enough, combine VRAM across machines with `llama.cpp` `--rpc` (`enif rpc-worker`) or multi-Mac MLX distributed launches (`mlx.launch`).
- **Built-in quantization, conversion and smart discovery.** Browse Hugging Face Hub with **GGUF**, **Safetensors** and **MLX** filtering, sorting (trending, downloads, likes, last modified, newest, file size) and hardware-aware recommendations. Download pre-quantized `mlx-community/*` repositories in one click, quantize GGUFs with `Fit server` / `Smart MoE` / `llama-imatrix`, or convert Safetensors to GGUF and Apple Silicon MLX right from Enif — even remotely on a cluster worker.
- **Several servers, one address — or GPU cloud.** Cluster mode sends each request to the server that already has the model loaded, supports opt-in worker self-registration and can copy selected models after checking every SHA-256 digest. Ready-to-deploy images and templates cover RunPod (Pods, Load-Balancing Serverless, Queue-Based Serverless and Instant Clusters), Vast.ai, Modal and Lambda Labs.
- **Local first, cloud when needed.** Routing presets give apps a stable model name, try local models first and fall back to OpenAI-compatible, Anthropic or Gemini providers (plus cloud quick templates), with streams and tools translated.
- **Desktop, browser or terminal.** A desktop app for your own PC, a full web UI for servers and teams, and a CLI for scripts, all driving the same server.

## Install

| Platform | How |
|---|---|
| **Windows** | `enif-<version>-setup.exe` (per-user, no admin rights, updates itself) or the portable `enif-<version>-windows-x64.zip` from [Releases](https://github.com/rennerdo30/enif/releases) |
| **macOS** (Apple Silicon) | `curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh \| sh` or the `macos-aarch64` archive |
| **Linux desktop** | `curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh \| sh -s -- --gui` or the `linux-x86_64` archive |
| **Linux server** | `curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh \| sudo sh -s -- --system` installs a systemd service with the web UI on port 1234 and the llama.cpp build for your GPU. Drop `sudo` and `--system` for a user install. |
| **Docker** | `docker run -d --gpus all -p 1234:1234 -v enif-data:/var/lib/enif ghcr.io/rennerdo30/enif:<version>-cuda`. Also published for AMD (`-rocm`), CPU/ARM64 (`-cpu`) and RunPod Queue-Based Serverless (`-runpod-serverless`). The `cuda`, `rocm`, `cpu`, `runpod-serverless` and `latest` tags follow stable releases only. See [Cloud deployment](docs/cloud-deployment.md). |

Every release ships `SHA256SUMS.txt` for all archives. The Windows and macOS binaries are not signed or notarized; see [Installation](docs/installation.md) for details and the manual install.

## Quick start

```bash
# 1. Start the server (or open the desktop app)
enif serve

# 2. Get a model from Hugging Face, or use Models → Discover in the app
enif pull bartowski/Qwen_Qwen3-8B-GGUF --quant Q4_K_M

# 3. Ask it something; the first request loads the model
curl http://127.0.0.1:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen3-8B-Q4_K_M", "messages": [{"role": "user", "content": "Hello"}]}'
```

Any OpenAI SDK works with the base URL `http://127.0.0.1:1234/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="<your inference key>")
reply = client.chat.completions.create(
    model="Qwen3-8B-Q4_K_M",
    messages=[{"role": "user", "content": "Hello"}],
)
print(reply.choices[0].message.content)
```

Coding agents that speak the Anthropic API point at the server root and use a [routing preset](docs/providers-and-routing.md) as the model. Open WebUI, LangChain and other tools need only the base URL, a key and a model name. Without inference keys `/v1` is open to anyone who can reach the server; create an *Inference only* key to require one. See [Connecting clients](docs/clients.md) and [Security](docs/security.md).

## One endpoint, every kind of model

| Endpoint | Engine | |
|---|---|---|
| `/v1/chat/completions`, `/v1/completions` | `llama.cpp`, Apple Silicon MLX | Chat with streaming, tools and images; single-Mac or multi-Mac distributed (`mlx.launch`) |
| `/v1/embeddings` | `llama.cpp` | Embeddings |
| `/v1/rerank` (also `/v1/reranking`) | `llama.cpp` | Document reranking |
| `/v1/audio/transcriptions`, `/v1/audio/translations` | `whisper.cpp`, managed ONNX Runtime | Speech-to-text (including **Parakeet-TDT 0.6B v2/v3** on CUDA, CoreML, DirectML or CPU with pure-Rust `mp3`/`flac`/`ogg`/`m4a`/`aac`/`webm` decoding) |
| `/v1/audio/speech` | `llama.cpp`, managed ONNX Runtime | Text-to-speech (`wav`, `pcm`, `flac`, `mp3`, `opus`, optional `ffmpeg` `aac`, `sse`/`audio` streaming; **Kokoro-82M** EN/ES/IT/PT/FR with numbers + voice blending, **tiny-voca**) |
| `/v1/realtime` | WebSocket voice pipeline | OpenAI Realtime voice calls with **Silero neural VAD v6.3** (RMS fallback), barge-in cancellation, STT, chat hand-off and TTS |
| `/v1/images/generations`, `/v1/images/edits` | `stable-diffusion.cpp` | Image generation |
| `/v1/messages`, `/v1/messages/count_tokens` | every target | Anthropic Messages API for coding agents |
| `/v1/responses` | every target | OpenAI Responses API with SSE streaming, persistent `previous_response_id` chaining, `store`, and `GET`/`DELETE /v1/responses/{id}` |

`/v1/models` lists every library model, routing preset, cluster model and provider model that clients can use. The full reference is in [HTTP API](docs/api.md).

## Sharing a GPU

Keep Whisper ready for low-latency transcription while larger language models take turns: choose **Always ready** in [Presets](docs/presets.md), leave GPU layers on automatic for the other models and request them by name. Enif protects the pinned model and waits for active requests to finish before freeing space.

![Web dashboard with two GPUs, measured and planned memory, a language model and pinned Whisper](docs/images/web.webp)

[Automatic scheduling](docs/scheduling.md#automatic-scheduling) learns memory use and performance by model, preset and GPU. Enif can preload a recurring workload in spare capacity, check inference while idle and restart a crashed engine. An interrupted request can still fail. Configure these features in **Settings** on the web or **Statistics** on desktop.

## Models larger than your GPU

In a mixture-of-experts model each token uses only a few experts. Enif reads the GGUF metadata, keeps attention and shared weights on the GPU, moves expert weights to system RAM and plans the split for your hardware. On a 16 GiB Radeon RX 9070 XT, Qwen3-Coder-Next (45.2 GiB) decodes at **8.44 tok/s** with the experts of 36 layers in RAM, 34% faster than naive layer offload. Hot-expert pinning, an expert cache, NVMe direct I/O and `enif tune` cover the rest; see [Large MoE models](docs/moe.md) and the [benchmarks](#benchmarks).

## Sharing models between servers

[Cluster routing](docs/cluster.md) sends requests to servers that offer the model. Libraries stay independent by default. For [automatic copies](docs/cluster.md#automatic-model-copies), allow imports on a trusted worker and choose the models to send from the master. Enif verifies shards and companion files before adding a model to the worker's library. Clearing the selection leaves existing files in place.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/images/cluster-light.webp">
  <img src="docs/images/cluster.webp" alt="Cluster view with one worker, GPU memory, queue depth and the transfer status of selected models">
</picture>

The web screenshots use example data. See [Benchmarks](#benchmarks) for measurements on real hardware.

## The desktop app

| | |
|---|---|
| ![Models Library: installed LLMs, embeddings, Whisper STT and Stable Diffusion models with MoE, Pinned and VRAM fit gauges](docs/images/models.webp) | ![Presets Studio: per-model launch settings, pinned residency, MoE offload and live VRAM budget](docs/images/presets.webp) |
| **Models Library** scans local GGUF, Whisper GGML `.bin`, and Stable Diffusion `.safetensors`/`.ckpt`/`.gguf` folders (auto-grouping shards, `mmproj` projectors, and VAE/CLIP/T5 companions), detects MoE layouts, and shows live GPU fit before you load. | **Load Preset Studio** tunes context, KV quant, embeddings/reranking, pinned residency & startup auto-load, MoE offloading, and Whisper/Stable Diffusion engine parameters with a live VRAM budget bar. |
| ![Hardware & Runtime: GPU/CPU telemetry, llama.cpp channel selector and Companion Engines (whisper.cpp & stable-diffusion.cpp)](docs/images/hardware.webp) | ![Discover: Hugging Face Hub GGUF search with per-quantization GPU fit estimates](docs/images/discover.webp) |
| **Hardware & Companion Engines** detects NVIDIA CUDA, AMD Vulkan/ROCm, Apple Metal and CPU/RAM telemetry, and installs `llama.cpp` (Official or Enif fork), `whisper.cpp` and `stable-diffusion.cpp` in one click. | **Hugging Face Hub** discovery compares quantizations against your GPU VRAM before downloading, with resumable transfers, SHA-256 verification, and a choice of light or dark theme. |

## Features

- **Server-first gateway:** One-click OpenAI-compatible HTTP server (`http://127.0.0.1:1234/v1` by default) with live TTFT, completion token/s throughput sparkline, request/response inspector, JIT model loading on incoming API requests, and configurable idle VRAM unload. Works as an OpenAI connection in Open WebUI and any OpenAI SDK.
- **Unified multi-engine GPU scheduler:** Share one GPU cleanly across LLMs (`llama.cpp` and Apple Silicon MLX via `mlx_lm.server`), embeddings & `/v1/rerank`, speech-to-text (`whisper.cpp` and ONNX **Parakeet-TDT 0.6B v2/v3** on `/v1/audio/transcriptions` & `/translations`), text-to-speech (`llama.cpp` TTS, ONNX **Kokoro-82M**, and CPU-only **tiny-voca** on `/v1/audio/speech`), `/v1/realtime` voice calls with **Silero neural VAD v6.3**, and image generation (`stable-diffusion.cpp` on `/v1/images/generations` & `/edits`). Pin always-hot utility models (`keep_loaded`) and preload them on startup (`load_on_startup`) while larger models swap smoothly on demand.
- **Smart request queue:** When a requested model doesn't fit next to the loaded ones (slot count and estimated VRAM), requests wait instead of failing. Pinned models stay resident, busy models finish their running requests before they're swapped out, every request waiting for a model runs in the same load, concurrent requests share one load, and the oldest request decides the next swap so no model starves.
- **Cluster mode & cloud deployment:** Combines model listings, accounts for loaded models and queue depth when routing requests, supports opt-in worker self-registration (`POST /api/cluster/register`), skips offline workers, and can copy selected models between trusted nodes. Includes `GET /ping` readiness (`204`/`200`/`503`) + companion `PORT_HEALTH`, `enif rpc-worker` multi-pod VRAM merging, `cuda`/`rocm`/`cpu`/`runpod-serverless` Docker images, and templates for RunPod (4 modes), Vast.ai, Modal and Lambda Labs ([Cloud deployment](docs/cloud-deployment.md)).
- **Sortable discovery, recommendations & conversion:** Search Hugging Face Hub across **GGUF** and **Safetensors** repositories, sort by trending, downloads, likes, last modified, newest or file size, and inspect hardware-aware recommendations. Quantize local GGUFs (`Fit server`, `Smart MoE`, custom tensor rules, `llama-imatrix`) and convert Safetensors checkpoints to GGUF or Apple Silicon MLX with `uv`-managed isolated Python virtual environments, optional HF `revision` pinning and remote cluster node forwarding.
- **Providers and routing presets:** Use OpenAI-compatible, Anthropic and Gemini APIs next to your local models, and define model names such as `coder` that try local models first and fall back to the cloud, with rules for long prompts, tools, images and reasoning effort levels plus per-preset/per-rule `reasoning_effort`, `temperature`, `top_p`, and `max_tokens` settings. Streams, tools and usage are translated between protocols, and `/v1/messages` serves coding agents that speak the Anthropic API ([guide](docs/providers-and-routing.md)).
- **Usage & GPU statistics:** Requests, tokens, prompt cache hits, latency percentiles, generation and prefill speed, failures and cost over up to 90 days—by model, client, server and preset—plus continuous per-GPU utilization, VRAM, temperature and power history over time.
- **Web UI and multi-user access:** Manage a headless server from the browser: dashboard, cluster nodes, models, Hugging Face downloads, runtime & companion engine installs, load presets, playground, settings. Local accounts, OpenID Connect single sign-on (GitLab, Keycloak, Authentik, Entra ID, Google) with group-to-role mapping, reverse-proxy authentication, viewer/operator/admin roles and scoped API keys.
- **Hardware-native runtimes:** Auto-detects discrete & integrated GPUs (live load, VRAM, temperature, power, clocks, PCIe link, driver and VBIOS/firmware) and rich CPU/host telemetry (clocks, temp, L2/L3 cache, topology, SIMD instruction sets), installs matching prebuilt `llama.cpp` (Official or `rennerdo30/llama.cpp` `enif` fork), `whisper.cpp`, `stable-diffusion.cpp`, and managed ONNX Runtime (CPU, CUDA, CoreML + Silero VAD) binaries in one click, manages Apple Silicon MLX environments (`mlx-lm`), or points to custom builds.
- **Oversized MoE hosting & auto-tune:** Parses GGUF Mixture-of-Experts metadata (`expert_count`, `expert_used_count`, `expert_feed_forward_length`, `leading_dense_block_count`, `attention.{key,value}_length`) to automatically configure `-ncmoe` / `-cmoe`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--moe-pin-mib` / `--moe-expert-stats` hot-expert pinning, `--no-repack` on Apple Silicon/ARM64, and `LLAMA_MOE_CACHE_DIRECT_IO` NVMe streaming—plus `enif tune` to benchmark and apply the fastest settings per model.
- **Zero lock-in GGUF library:** Link any existing folder of `.gguf` files, import individual files, or pull straight from Hugging Face Hub with pre-download VRAM fit estimates and SHA-256 verification.
- **CLI:** Run headless servers, inspect hardware, search/pull models, manage loaded slots, accounts, API keys and the background service (systemd or launchd) from any terminal with `enif`.
- **Safe updates:** Named, scoped API keys, a CORS toggle, LAN (`0.0.0.0`) or localhost binding, curl / Python / TypeScript snippets ready to copy, and verified in-app updates against `SHA256SUMS.txt` on Windows.

## Documentation

The full documentation is in [`docs/`](docs/README.md): [getting started](docs/getting-started.md), [concepts](docs/concepts.md), guides for [models](docs/models.md), [load presets and auto-tune](docs/presets.md), [large MoE models](docs/moe.md), [scheduling](docs/scheduling.md), [clients](docs/clients.md), [providers and routing](docs/providers-and-routing.md), [cluster](docs/cluster.md), [cloud deployment](docs/cloud-deployment.md), [security](docs/security.md) and [operations](docs/operations.md), plus references for the [CLI](docs/cli.md), [`config.toml`](docs/configuration.md) and the [HTTP API](docs/api.md).

## CLI Quick Reference

```bash
# Inspect GPUs, VRAM, RAM and recommended backend
enif hw

# Install or check managed runtimes (llama.cpp, whisper.cpp, stable-diffusion.cpp, ONNX Runtime)
enif runtime install
enif runtime install --channel enif-fork
enif runtime install --engine whisper
enif runtime install --engine sd
enif runtime install --engine onnx
enif runtime status

# Quantize local GGUFs and convert Safetensors to GGUF or Apple Silicon MLX
enif quantize qwen3-30b-a3b-Q8_0 --recipe smart-moe-dynamic --imatrix
enif convert install gguf
enif convert gguf Qwen/Qwen2.5-7B-Instruct --quant Q4_K_M --imatrix
enif convert mlx Qwen/Qwen2.5-7B-Instruct --bits 4 --group-size 64

# Search and download GGUF, Safetensors or pre-quantized MLX models from Hugging Face Hub
enif search "Qwen3-Coder" --format gguf
enif search "Qwen3-8B" --format mlx
enif pull bartowski/Qwen2.5-Coder-14B-Instruct-GGUF --quant Q4_K_M

# Remote conversion on a cluster worker
enif quantize qwen3-30b-a3b-Q8_0 --node gpu-worker-2 --recipe fit-server

# List local GGUFs with parsed parameter counts and GPU fit
enif ls

# Start the OpenAI-compatible HTTP server (or a private-network RPC VRAM worker)
enif serve --host 127.0.0.1 --port 1234
enif rpc-worker --host 10.0.0.2 --port 50052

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

## Benchmarks

### Apple M6 Mac Mini (32 GB Unified Memory · Metal 4)

Measured on a quiet **Mac mini (`Mac18,5`, Apple M6 12-core CPU / 12-core GPU, 32 GB Unified Memory, `25,559 MiB` Metal working set)** running Enif (`2d42a2b`) and the `rennerdo30/llama.cpp` `enif` fork (`8430853`, Metal 4 + Accelerate + ARM SME). All runs greedy (`--temp 0 --seed 42`, `-fa on`, single stream `-np 1`, 192 output tokens).

![Enif Hosting Features on Apple M6 Mac Mini](docs/benchmarks/mac-mini-features.svg)

![Oversized MoE Strategies on Apple M6 Mac Mini](docs/benchmarks/mac-mini-moe-oversized.svg)

<details>
<summary>Full Apple M6 Mac Mini benchmark tables (Auto-Tune, KV quant, Prompt cache, MTP &amp; 80B MoE)</summary>

#### 1. Auto-Tune (`enif tune`) End-to-End — `Qwen3.5-35B-A3B-UD-Q4_K_M` (`21.07 GiB` · 256×8 hybrid MoE)

Enif probed `capabilities.moe_pin: true` and ran 8 trials automatically across micro-batch sizes, `-ncmoe` layer counts, dynamic expert cache (`cpu 95%`), and hot-expert pinning (with ~18.2 GiB free unified VRAM reported):

| Trial | Settings | Prompt (`pp`) | Reply (`tg`) | Winner |
|---:|---|---:|---:|---|
| 1 | `ub 512`, `-ncmoe 13`, cache off | 279 tok/s | 38.8 tok/s | Baseline |
| 2 | `ub 2048`, `-ncmoe 12`, cache off | 278 tok/s | 39.2 tok/s | |
| 3 | `ub 4096`, `-ncmoe 12`, cache off | 269 tok/s | 39.1 tok/s | |
| **4** | **`ub 2048`, `-ncmoe 10`, cache off** | **310 tok/s (+11%)** | **39.8 tok/s (+3%)** | **Best overall & fastest prompts** |
| 5 | `ub 2048`, `-ncmoe 14`, cache off | 245 tok/s | 38.2 tok/s | |
| 6 | `ub 2048`, `-ncmoe 16`, cache off | 218 tok/s | 37.7 tok/s | |
| **7** | **`ub 2048`, `-ncmoe 10`, cache 512 MiB** | **304 tok/s (+9%)** | **40.0 tok/s (+3%)** | **Fastest replies** |

#### 2. KV Cache Quantization — `Qwen3.5-35B-A3B` (`-ngl 999 -c 32768 -ub 2048`)

| KV Type | KV Buffer | Context Total (KV + recurrent) | Load | Prefill (`pp`) | Decode (`tg`) |
|---|---:|---:|---:|---:|---:|
| `f16` | 640.0 MiB | 702 MiB | 2.05 s | 1,031.2 tok/s | **46.05 tok/s** |
| `q8_0` | 340.0 MiB (**-47%**) | 405 MiB | 1.53 s | 1,017.1 tok/s | 45.74 tok/s |
| **`q4_0`** | **180.0 MiB (-72%)** | **245 MiB** | **1.28 s** | **1,035.1 tok/s** | 45.66 tok/s |

#### 3. Prompt Cache Reuse — `Qwen3.5-35B-A3B` (`2,943`-token system prefix, `--ctx-checkpoints 64`)

| Turn | Evaluated (`prompt_n`) | Reused (`cache_n`) | Prompt Eval | TTFT Speedup | Decode (`tg`) |
|---|---:|---:|---:|---:|---:|
| Cold (`cache_prompt=false`) | 2,943 | 0 | 3,170.5 ms | 1.0× | 45.13 tok/s |
| **Follow-up turn (new user msg)** | **24** | **2,918** | **161.9 ms** | **19.6×** | **45.07 tok/s** |
| Same prefix (`cache_prompt=true`) | 4 | 2,939 | 43.5 ms | 72.9× | 44.91 tok/s |

#### 4. Speculative Decoding (Built-in MTP) — `Qwen3.5-35B-A3B` (`-ngl 999 -c 16384 -ub 2048`)

| Config | Flags | Draft Acceptance | Prefill (`pp`) | Decode (`tg`) | Speedup |
|---|---|---:|---:|---:|---:|
| MTP Off | *(none)* | — | 1,019.0 tok/s | 46.09 tok/s | 1.00× |
| MTP Tuned | `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.7` | 94.9% (`112/118`) | 907.6 tok/s | 61.70 tok/s | 1.34× |
| **MTP Default** | **`--spec-type draft-mtp`** | **83.4% (`136/163`)** | **851.0 tok/s** | **69.05 tok/s** | **1.50×** |

#### 5. Oversized 80B MoE — `Qwen3-Coder-Next-Q4_K_M` (`45.20 GiB` · 1.41× total RAM · 48L · 512×10 MoE · `-c 4096 -ub 2048`)

All active cache/pin rows pass `--no-repack` (`-nr`, now automatic in Enif on Apple Silicon/ARM64 whenever MoE cache or pinning is active).

| Strategy | Key Flags / Env | Load | Prefill (`pp`, best) | Decode (`tg`, Turn 1 → Turn 2) |
|---|---|---:|---:|---:|
| Without `-nr` *(ARM64 repack bug)* | `-cmoe --moe-cache-mib 8192` | 107.9 s | 10.4 tok/s | 4.28 → 6.01 tok/s |
| Static layers `-ncmoe 34` | `-nr -ncmoe 34` (14L GPU) | 15.8 s | 21.1 tok/s | 6.25 → 6.29 tok/s |
| Static layers `-ncmoe 38` | `-nr -ncmoe 38` (10L GPU) | 18.9 s | 21.7 tok/s | 7.81 → 7.17 tok/s |
| Baseline `-cmoe` | `-nr -cmoe` (cache 0) | 16.3 s | 25.4 tok/s | 10.60 → 9.07 tok/s |
| Direct I/O OFF (`mmap`) | `LLAMA_MOE_CACHE_DIRECT_IO=0` + LRU 8 GiB (`cs 0.95`) | 17.9 s | 28.6 tok/s | 5.48 → 8.86 tok/s |
| Direct I/O ON (NVMe) | `LLAMA_MOE_CACHE_DIRECT_IO=1` + LRU 8 GiB (`cs 0.95`) | **15.6 s** | 91.9 tok/s | 6.01 → 11.60 tok/s |
| Dynamic LRU 8 GiB (`cs 0.95`) | `-nr -cmoe --moe-cache-mib 8192 --moe-cache-cpu-share 0.95` | 16.1 s | 92.1 tok/s | 6.03 → 11.55 tok/s |
| **Hybrid Pin 6 GiB + LRU 2 GiB (`cs 0.0`)** | **`--moe-pin <stats> --moe-pin-mib 6144 --moe-cache-mib 2048`** | **16.6 s** | **96.0 tok/s** | **15.28 → 15.53 tok/s** |
| **Dynamic LRU 8 GiB (`cs 0.0`)** | **`-nr -cmoe --moe-cache-mib 8192 --moe-cache-cpu-share 0.0`** | **16.1 s** | **90.5 tok/s** | **15.51 → 16.53 tok/s** |
| **Online Warmup Pin 8 GiB** | **`-nr -cmoe --moe-pin-mib 8192 --moe-pin-warmup 256`** | **18.4 s** | **63.7 tok/s** | **10.46 → 18.81 tok/s** |
| **Static Hot-Expert Pin 8 GiB** | **`-nr -cmoe --moe-pin <stats> --moe-pin-mib 8192`** | **18.6 s** | **88.1 tok/s** | **6.87 → 18.85 tok/s** |

</details>

---

### Desktop 16 GiB GPU (`AMD Radeon RX 9070 XT` · Vulkan0)

Measured on **AMD Radeon RX 9070 XT (16 GiB, `Vulkan0`) + AMD Ryzen 9 9950X3D2 + 64 GiB DDR5** (`-fa on -c 4096 --temp 0 --seed 42`, single stream). All three models **exceed 16 GiB VRAM** (**1.24× to 3.65× VRAM**).

![Oversized MoE Inference Benchmarks on a 16 GiB GPU](docs/benchmarks/moe-oversized-comparison.svg)

![Static Layer Pinning (-ncmoe) Scaling on Qwen4-35B-A3B](docs/benchmarks/moe-ncmoe-scaling.svg)

<details>
<summary>Full 16 GiB GPU benchmark tables (including hot-expert pinning &amp; cpu-share 0.95)</summary>

#### 1. `Qwen3-Coder-Next` (`Q4_K_M` · **45.2 GiB** · 2.82× VRAM · 48L · 512×10 MoE) — `enif` Fork Hot-Expert Pinning &amp; `cpu-share` (`-cmoe`, 8 GiB VRAM budget, held-out Prompt A 459 tok / Prompt B 251 tok)

| Configuration | Prompt A `pp` | Prompt A `tg` | Prompt B `pp` | Prompt B `tg` | Notes |
|---|---:|---:|---:|---:|---|
| Baseline (`-cmoe`, cache 0) | 4.85 tok/s | 5.81 tok/s | 4.89 tok/s | 9.15 tok/s | All experts on CPU |
| LRU 8 GiB (`cpu-share 0.0`) | 5.60 tok/s | 2.69 tok/s | 5.32 tok/s | 3.14 tok/s | PCIe miss-upload thrashing on 512 experts |
| Hybrid 2 GiB LRU + 6 GiB Pin (`cs 0.0`) | 6.07 tok/s | 4.35 tok/s | 9.20 tok/s | 4.87 tok/s | +55–62% decode vs LRU (`cs 0.0`) |
| **Pin 8 GiB Static (`--moe-pin`, zero-sync)** | **6.46 tok/s** | **6.40 tok/s** | **16.12 tok/s** | **9.11 tok/s** | +138–190% decode vs LRU (`cs 0.0`), 98 vs 146 graph splits |
| Pin 8 GiB Online Warmup (`--moe-pin-warmup 256`) | 5.33 tok/s | 3.21 tok/s* | 7.73 tok/s | 8.99 tok/s | *Includes one-time 8 GiB preload; Prompt B matches static |
| **LRU 8 GiB (`cpu-share 0.95`)** | **5.31 tok/s** | **8.69 tok/s** | **24.94 tok/s** | **14.63 tok/s** | Adaptive cache + 95% misses on CPU (Enif Auto on Vulkan) |

#### 2. `Qwen4-35B-A3B` (`UD-IQ1_S` · **19.8 GiB** · 1.24× VRAM · 41L · 256×8 MoE · `llama.cpp b13070`)

| Strategy | Load | Prefill (`pp`) | Decode (`tg`) |
|---|---:|---:|---:|
| Naive layer offload (`-ngl 26`) | 3.0 s | 90.82 tok/s | 41.53 tok/s |
| `-cmoe` (cache `0`) | 1.5 s | 48.37 tok/s | 37.20 tok/s |
| `-cmoe` + `--moe-cache-mib 10240` | 2.5 s | 47.44 tok/s | 33.08 tok/s |
| `-cmoe` + `--moe-cache-mib 10240` + `DIRECT_IO=1` | 2.6 s | 47.50 tok/s | 24.45 tok/s |
| `-ncmoe 20` (cache `0`, 21L GPU) | 2.9 s | 90.03 tok/s | 56.63 tok/s |
| `-ncmoe 16` (cache `0`, 25L GPU) | 3.1 s | 109.26 tok/s | 62.01 tok/s |
| **`-ncmoe 14` + `--moe-cache-mib 1024` (27L GPU)** | **3.4 s** | **126.94 tok/s** | **65.16 tok/s** |

#### 3. `Qwen3-Coder-Next` (`Q4_K_M` · **45.2 GiB** · `-ncmoe` vs `-ngl` · `llama.cpp b13070`)

| Strategy | Load | Prefill (`pp`) | Decode (`tg`) |
|---|---:|---:|---:|
| Naive layer offload (`-ngl 12`) | 65.8 s | 1.66 tok/s | 6.29 tok/s |
| `-cmoe` (cache `0`) | 41.4 s | 1.89 tok/s | 8.04 tok/s |
| `-cmoe` + `--moe-cache-mib 4096` (`cs 0.0`) | 48.8 s | 2.64 tok/s | 1.59 tok/s |
| `-ncmoe 37` + `--moe-cache-mib 1024` (`cs 0.0`) | 67.7 s | **3.22 tok/s** | 1.21 tok/s |
| **`-ncmoe 36` (cache `0`, 12L GPU)** | **68.4 s** | 1.62 tok/s | **8.44 tok/s** |

#### 4. `gpt-oss-120b` (`Q4_K_M` · **58.5 GiB** · 3.65× VRAM · 36L · 128×4 MoE · >free RAM · `llama.cpp b13070`)

| Strategy | Load | Prefill (`pp`) | Decode (`tg`) |
|---|---:|---:|---:|
| **Naive layer offload (`-ngl 7`)** | 104.3 s | 0.88 tok/s | **3.89 tok/s** |
| `-ncmoe 30` (cache `0`, 6L GPU) | 84.5 s | 0.89 tok/s | 2.22 tok/s |
| `-cmoe` + `--moe-cache-mib 4096` (`DIRECT_IO=0`, mmap) | 86.3 s | 0.79 tok/s | 1.76 tok/s |
| `-cmoe` (cache `0`) | 81.2 s | 0.74 tok/s | 1.45 tok/s |
| `-cmoe` + `--moe-cache-mib 4096` (`DIRECT_IO=1`, NVMe) | **80.9 s** | **1.32 tok/s** | 1.21 tok/s |

</details>

### Key Takeaways (Why Enif's `Auto` Planner Works This Way)

- **Discrete PCIe GPUs vs Apple Silicon Unified Memory need different MoE cache defaults:**
  - On **discrete PCIe GPUs (Vulkan/ROCm)**, uploading every cache miss over PCIe thrashes 256–512-expert MoEs (`2.69 tok/s` at `cpu-share 0.0` vs **`14.63 tok/s`** at `cpu-share 0.95`). Enif's `Auto` planner uses static `-ncmoe` when ≥20% of MoE layers fit in VRAM, and automatically sets `--moe-cache-cpu-share 0.95` when a small dynamic cache (<40% of offloaded experts) runs on discrete non-CUDA GPUs (CUDA stays at `0.0` so in-graph fills remain active).
  - On **Apple Silicon (Metal Unified Memory)**, there is no PCIe copy penalty: `cpu-share 0.0` beats `0.95` by **+43% warmed / 2.57× on Turn 1** (`15.5–16.5 tok/s` vs `6.0–11.6 tok/s`), and Enif automatically passes `--no-repack` (`-nr`) whenever MoE cache or pinning is active on ARM64/Metal so `CPU_REPACK` never silently disables the GPU cache (**7.3× faster load, 6.8× faster prefill, 2.8× faster decode**).
- **Hot-expert pinning (`--moe-pin-mib`) shines on skewed MoE routing:** On 80B `Qwen3-Coder-Next`, both static profiling (`--moe-pin`) and zero-setup online warmup (`--moe-pin-warmup 256`) reach **`18.85 tok/s`** on Apple M6 (**+78% over `-cmoe`, 2.4–3.0× over `-ncmoe`**) and **+138–190%** over `cpu-share 0.0` LRU on Vulkan. Enif automatically probes `llama-server --help` and uses pinning only when supported.
- **KV quant, Prompt Cache & MTP deliver massive free wins:** On Apple M6 `Qwen3.5-35B-A3B`, `q4_0` KV cuts 32K context memory by **-72%** with <1% speed change, Enif's automatic `--ctx-checkpoints 64` delivers **19.6× faster TTFT** on multi-turn hybrid conversations, and built-in `draft-mtp` boosts decode by **+50%** (`46.1 → 69.1 tok/s`).
- **NVMe Direct I/O when models exceed system RAM:** On Apple M6 (`45.2 GiB` on `32 GB` RAM), `LLAMA_MOE_CACHE_DIRECT_IO=1` speeds up prefill by **3.2–6.5×** (`14.1 → 91.9 tok/s`) and decode by **+31%** (`8.86 → 11.60 tok/s`). On `58.5 GiB` `gpt-oss-120b` on desktop Vulkan, Direct I/O speeds up prefill by **+67%** while `mmap` keeps hot pages in OS RAM for **+45%** faster decode. Both modes are one click away in Enif's Load Preset Studio and `enif load --moe-direct-io`.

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
| [`website`](website) | The [enif.renner.dev](https://enif.renner.dev/) homepage: static pages over a three.js scene, deployed with GitHub Pages ([notes](website/README.md)). |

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
