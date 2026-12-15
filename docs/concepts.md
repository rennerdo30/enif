# Concepts

This page explains how Enif fits together: what runs where, what happens to a request, and the few terms the rest of the documentation uses. Read it once; the other pages assume it.

## The pieces

```text
 clients (SDKs, Open WebUI, agents)        browser                 enif CLI
            │  /v1 (OpenAI, Anthropic)       │  /api, web UI           │  /enif, /api
            ▼                                ▼                         ▼
 ┌──────────────────────────── Enif server (enif serve or the desktop app) ───────────────────┐
 │  gateway ─ routing presets ─ providers ─ cluster   │  auth   │  statistics  │  auto-tune     │
 │                     scheduler (queue, swaps, GPU memory budget)                           │
 │                     runtime manager (starts and stops local engine processes)             │
 └───────────────────────────────────────────────────────────────────────────────────────────┘
            │                       │                                │
     llama-server (model A)   whisper-server (speech)        other Enif servers / cloud APIs
```

- **Enif server.** One program, `enif`, contains everything: the API gateway, the web UI, the scheduler and the process manager. You run it headless with `enif serve` (or as a service), or inside the desktop app. See [Installation](installation.md).
- **Runtimes.** Each loaded model runs in its own process on a private local port. Enif uses `llama-server` for language, vision, embeddings, reranking and text-to-speech, `whisper-server` for transcription and translation, and `sd-server` for image generation. See [Installation](installation.md).
- **Model library.** Enif scans your folders for weights, shards and companions. It reads GGUF metadata such as layer counts, experts and tensor sizes to plan memory. See [Models](models.md).
- **Web UI and desktop app.** Two front ends to the same server. The web UI is the full management interface; the desktop app is meant for local use on one PC. See [Web UI](web-ui.md) and [Desktop app](desktop.md).
- **CLI.** `enif` also manages a running server (`ps`, `load`, `tune`, …) and does offline tasks (`ls`, `pull`, `hw`, `runtime install`). See [CLI](cli.md).

## What happens to a request

1. **A client calls `/v1`** with a model name, for example `POST /v1/chat/completions` with `"model": "qwen3-30b"`. Anthropic-style clients call `/v1/messages`; Enif translates between the formats.
2. **Authentication.** If `/v1` is protected, the request needs an API key with inference access. See [Security](security.md).
3. **Name resolution.** The name can be a [routing preset](providers-and-routing.md) (`coder`), a provider model (`openrouter/...`), a model on another [cluster](cluster.md) node, or a local model by id or a unique part of it. A routing preset can try several targets in order until one answers.
4. **Scheduling.** For a local model the [scheduler](scheduling.md) chooses a compatible engine and queues a load if needed. It can free space by unloading idle, unpinned models. Active requests keep their models until they finish.
5. **Inference.** The engine sends the result back through Enif to the client. A model loaded just for prediction or an idle check stays out of default routing until explicitly requested.
6. **Accounting.** Tokens, speed, cache hits, queue time and errors are recorded in the request log and in [statistics](web-ui.md#statistics).

## Terms used in these docs

**GGUF.** The model file format of llama.cpp. One file (or several numbered shards) holds the weights and metadata. The *quantization* in the name (`Q4_K_M`, `Q8_0`, `IQ2_XXS`, …) says how strongly the weights are compressed: lower numbers are smaller and faster, with some loss of quality.

**Model id.** How Enif names a local model: the path below the model folder without `.gguf`, for example `bartowski/Qwen_Qwen3-8B-GGUF/Qwen_Qwen3-8B-Q4_K_M`. Clients can use any unique part of it. See [Models](models.md).

**Load preset.** The settings a model is started with: context length, KV cache type, GPU layers, batch sizes, MoE options and more. There is a default preset, a preset per model, and [variants](models.md#model-variants) (several presets for one file under different names). See [Load presets](presets.md).

**Context and KV cache.** The context length is how many tokens (prompt plus answer) a request can hold. For every token in the context the model keeps keys and values in the *KV cache* in GPU memory, so a longer context costs memory. Quantizing the KV cache (`q8_0`) halves that cost with little quality loss.

**Slot.** A loaded model and its engine process, including the memory it uses. Inside one slot llama.cpp can serve several requests in parallel (*parallel slots*, `-np`).

**GPU memory budget.** Enif plans how much GPU memory each model needs before loading it, from the tensor table, the KV cache layout and the compute buffers, and keeps the sum under 95% of your GPU memory. After a model has run once, Enif remembers its measured size. See [GPU memory planning](presets.md#gpu-memory-planning).

**Mixture of experts (MoE).** Models such as Qwen3-30B-A3B or gpt-oss have many *experts* per layer but use only a few for each token. Enif can keep the experts in system RAM and the rest on the GPU, so models much larger than your GPU memory still run at useful speed. See [Large MoE models](moe.md).

**Prefill and decode.** Answering has two phases: *prefill* processes the prompt (fast, many tokens per second, scales with the micro-batch size) and *decode* generates the answer one token at a time (slower, limited by memory bandwidth). Statistics and [auto-tune](presets.md#auto-tune) report both.

**Prompt cache.** llama.cpp keeps the processed prompt of each conversation. When the next turn starts with the same text, only the new part is processed. This is the same idea as prompt caching at commercial APIs; it makes multi-turn chats and coding agents much faster. In a [cluster](cluster.md), follow-up turns go back to the server that holds the cache.

**Speculative decoding (MTP).** Some models ship small *multi-token prediction* heads or draft files that guess several tokens ahead; the main model checks the guesses in one pass. When guesses are right, generation is 30–70% faster. See [Load presets](presets.md).

**Roles and scopes.** People sign in as *viewer*, *operator* or *admin*; API keys carry a scope (*inference*, *viewer*, *operator*, *admin*). Viewers look, operators run and load models, admins change settings and accounts. See [Security](security.md).

## One server, a cluster, or cloud APIs

- **One server** is the default: Enif manages the GPUs of the machine it runs on.
- **A cluster** is one Enif server (the *master*) that routes requests to other Enif servers (*workers*), each with its own GPUs, models and queue. Each library is independent unless you [enable copies for selected models](cluster.md#automatic-model-copies).
- **Providers** are cloud or remote APIs (OpenAI-compatible, Anthropic, Gemini) that you can call through Enif, alone or as a fallback in a routing preset. See [Providers and routing](providers-and-routing.md).

All three are reached through the same `/v1` address, so clients do not need to know where a model runs.
