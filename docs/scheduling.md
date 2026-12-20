# Scheduling and queueing

This page explains what happens between a client sending a request to `/v1` and a model answering it on one Enif server: when models load, how the request queue decides which model to swap in, which limits apply, and how parallel requests share a loaded model. Read it when you serve more models than fit on your GPUs at once, when clients report `429` or `503` errors, or when you want to tune the scheduling settings.

With several servers, each server still schedules its own GPUs exactly as described here; [Cluster](cluster.md) explains how the master picks a server.

## Overview

Every local model runs in its own engine process (`llama-server` for LLMs/VLMs/embeddings/rerankers, `whisper-server` for speech-to-text, or `sd-server` for image generation — one *slot* in Enif's terms). Enif's scheduler sits in front of all of these processes so one GPU budget orchestrates every modality cleanly:

1. A request for a model that is already loaded and ready is admitted immediately.
2. A request for a library model that is not loaded waits in a single queue. The scheduler loads the model if it fits next to the loaded ones, or frees room by unloading other models.
3. When the model is ready, every request waiting for it is admitted and forwarded to its engine.

Admitted requests hold a *lease* on their model until the response, including a streamed response, has ended. A model with leases counts as busy and is never killed to make room; it is drained instead (see [Draining](#draining-busy-models)).

Manual loads (the **Load** button, `enif load`, `POST /api/models/load`) go through the same queue, so they also wait for room instead of overcommitting the GPU.

## Automatic scheduling

Enif remembers peak GPU memory, load time, request latency and generation speed in `scheduling.json` in its data directory. Profiles separate the model ID, file size, preset, backend and GPU identity. A measured peak gets a 5% margin. Automatic CUDA placement starts with the smallest available card that fits. After at least two successful requests on **each** fitting card, it compares average load time plus the time to serve 64 tokens, or average request latency for other tasks. It never runs a benchmark to fill in missing data.

- **Recovery** checks the owned engine process during telemetry. Enif allows two automatic restarts per model in five minutes. A startup memory error can retry once with CPU offload. An inference memory error waits for active requests to finish before recovery. Explicit GPU layers, splits and custom arguments constrain offload. Saved presets stay unchanged. An interrupted request can fail and the scheduler never replays it.
- **Predictive loading** uses successful local requests. Three recent uses with a typical interval between 10 seconds and 30 minutes can trigger a preload up to 30 seconds early. Only one unused prediction may stay resident. An explicit unload clears that model's prediction history and pauses background loads for an hour.
- **Idle checks** start after a minute and repeat about every 30 minutes. They exercise completion, embedding, reranking, transcription or image generation directly on the local process. The scheduler can temporarily load the smallest model of an otherwise absent installed engine. It releases that load after the check unless a real request took it over. Checks bypass providers, request statistics and prediction history. A failed check can reflect an unsupported test input. It does not by itself mark the engine dead.

Background loads require `jit_load`, an idle queue, spare memory and an available slot. They cannot evict another model. Checks yield to user traffic. Already-started engine initialization may take time to finish. Use **Settings** on the web or **Statistics** on desktop to disable these features individually.

## Just-in-time loading

With **Load models on request** on (Settings → Model scheduling, `jit_load`, default on), a request that names a library model that is not loaded queues and loads it. The first request for a large model therefore takes as long as the model needs to start; later requests are fast.

With it off, only loaded models answer. A request for an unloaded library model gets `404` with `Model '<id>' is not loaded. Load it in Enif or enable load-on-request.` A model that is loaded but currently finishing requests or reloading still queues normally, even with this setting off.

`/v1/models` follows the same rule: with JIT loading on it lists every library model (`"enif_state": "available_jit"` for unloaded ones); with it off it lists only loaded models (`"enif_state": "loaded"`).

### How a model name is matched

The `model` field is matched against the library in this order:

1. Exact model id.
2. Model id, ignoring case.
3. Display name, ignoring case.
4. Part of a model id, but only when exactly one model contains it. `qwen3-30b` finds `Qwen3-30B-A3B-Instruct-Q4_K_M` if no other model id contains that text; if two do, the request fails with `404` instead of silently picking one.

An empty model name or `default` picks the most recently used ready local model for the requested task without queueing. A background preload or idle check cannot change this choice. Explicitly load the model or request it by name to make it eligible. If no model qualifies, the request gets `503` with `No ready model for {task}. Load a compatible model first.`

Routing presets and provider models are resolved before this step; see [Providers and routing](providers-and-routing.md).

## The queue

All requests that cannot be admitted right away wait in one first-in, first-out queue, whatever model they want. The queue is shown live on the **Local Server** page (Request queue card) with the number of waiting requests per model and how long the oldest has waited.

### Head-of-line fairness

The scheduler plans in queue order. It walks through the distinct models the waiting requests ask for, oldest request first:

- If the model fits next to the loaded models, its load starts right away, and planning moves on to the next waiting model.
- If it does not fit, the scheduler frees room for it (see [Eviction](#eviction-which-model-makes-room)) and reserves that capacity. Later queued requests that are **CPU-only** (such as tiny ONNX speech models) or target a **different free CUDA device** without stealing capacity reserved for the head-of-line model bypass it and load immediately.

Waiters can be ordered by request priority (`Low`, `Normal`, `High`; FIFO within each priority), and `max_queue_per_client` (defaulting to half of `max_queue_length`; `0` disables) prevents a single client from exhausting the queue. Each queued entry reports its 1-based `position`, `estimated_wait_ms` (from learned load durations), and `client`.

If the last waiter for a loading user-triggered model disconnects — or an operator explicitly unloads a loading slot — the scheduler cancels the startup immediately instead of waiting for the full startup timeout.

The oldest waiting request therefore decides the next swap, so no model starves, even when one client sends a steady stream of requests for another model.

### Concurrent requests share one load

Ten requests for the same unloaded model start one load, not ten. All of them are admitted when that load is ready.

### Batches are served before swaps

When a model finishes loading, every request that was waiting for it at that moment forms a *batch*. The model cannot be chosen for eviction while any request of its batch is still waiting to be admitted, even if a request for another model is older. A swap is never wasted on a single request.

Example with room for one model, `a` loaded, and the queue `b, a, a, a`: the three `a` requests were waiting when `a` finished loading, so they run first. Then `a` drains and `b` gets its swap.

Requests that arrive while a model is loaded and ready are admitted immediately. Requests for a model that is already draining wait in the queue like any other request, so traffic for the draining model cannot keep it loaded forever.

### Pinned residency and startup loading

In **Presets** (`/presets`), any model can be marked **Keep loaded (pin)** (`keep_loaded = true`) and/or **Load on startup** (`load_on_startup = true`):

- **Pinned (`keep_loaded`)** models stay resident in VRAM permanently — neither LRU swapping nor the idle TTL reaper will evict them (you can still unload them manually). This is ideal for small, latency-sensitive models such as a Whisper speech-to-text model or an embedding/reranker model alongside large on-demand LLMs and image generators.
- Pinned models' VRAM is counted against the shared GPU budget, while pinned slots never deadlock on-demand model swaps by exhausting `max_loaded_models`.
- **Load on startup (`load_on_startup`)** loads those models automatically in the background when Enif starts (pinned and smallest models first).

### Eviction: which model makes room

When the oldest waiting model does not fit, the scheduler picks *victims* among the loaded models. A model is only a candidate if it is ready, no older (or equally old) waiting request wants it, and no request of its batch is still waiting. Candidates are ordered:

1. Idle models (no running requests) before busy ones.
2. Models with fewer waiting requests first.
3. Least recently used first.

The scheduler takes victims from the front of that list until the waiting model fits. If even all candidates together would not free enough room, nothing is unloaded and the request keeps waiting until the situation changes. Loading models are never victims.

### Draining busy models

An idle victim is unloaded immediately. A busy victim is *drained*: it finishes the requests it is already running but admits no new ones. The Local Server page shows it as **Finishing requests**. As soon as its last running request ends, it is unloaded and the waiting model loads.

Running requests are therefore never cut off by a swap. Only an explicit unload (the **Unload** button, `enif unload`, `POST /api/models/unload`) stops a model immediately and cancels its running requests. Unloading a model that is still loading marks it, and it is unloaded as soon as its load finishes.

### When a load fails

If `llama-server` exits during startup or times out, the load fails once any applicable [recovery attempt](#automatic-scheduling) is exhausted. Every request waiting for that model fails with `503` and the reason (for example the last error lines from `llama-server`, such as an out-of-memory message). Requests for other models are not affected.

A client that disconnects while its request is queued leaves the queue right away; it does not hold a place or trigger a load.

## Limits

| Setting (web UI) | `config.toml` key in `[server]` | Default | Meaning |
|---|---|---|---|
| Load models on request | `jit_load` | `true` | Requests naming an unloaded library model load it. |
| Max loaded models | `max_loaded_models` | `4` | Upper limit of models loaded at the same time, even when GPU memory is free (minimum 1). |
| VRAM-aware scheduling | `vram_aware_scheduling` | `true` | Also require that the model's estimated GPU memory fits the budget. |
| Unload when idle | `idle_ttl_secs` | `1800` (30 minutes) | Unload models that have been idle this long; `0` (Never) disables it. |
| Queue timeout | `queue_timeout_secs` | `300` | How long a request may wait, including the model load, before it fails with `503` (minimum 1). |
| Max queued requests | `max_queue_length` | `128` | Requests allowed to wait at once; further ones get `429` right away (minimum 1). |
| Max queued per client | `max_queue_per_client` | auto (half of `max_queue_length`) | Per-client cap inside the queue (`0` disables). |

All of these are under **Settings → Model scheduling** and take effect for the next request without a restart. The equivalent `config.toml` section:

```toml
[server]
jit_load = true
max_loaded_models = 4
vram_aware_scheduling = true
idle_ttl_secs = 1800
queue_timeout_secs = 300
max_queue_length = 128
```

See [Configuration](configuration.md) for the rest of the file.

### Max loaded models

This is a hard cap on concurrently loaded models. With VRAM-aware scheduling off it is the *only* capacity check, so set it to the number of models your GPUs can really hold. With VRAM-aware scheduling on, it still caps the count, for example to keep system RAM or CPU threads from being spread over too many processes.

### VRAM-aware scheduling and the budget

With this setting on, a model is loaded next to others only if the sum of the estimated GPU memory of all loaded models plus the new one stays within the *budget*: 95% of the total memory of the discrete GPUs (all GPUs if there are no discrete ones). The remaining 5% is headroom for the driver and compute buffers. The Local Server page labels the queue **VRAM-aware** or **Slot limit only** accordingly.

Where the numbers come from:

- **Estimate.** Before a model has run, Enif plans its memory from the GGUF tensor table and the load preset: weights placed on the GPU, the KV cache (the memory that holds the processed prompt and generated tokens) for the context length and parallel slots, compute buffers, and any projector or draft model. Mixture-of-experts models with experts kept in system RAM only count what stays on the GPU. See [Models](models.md) and [MoE](moe.md).
- **Learned size.** When the GPU driver reports per-process memory, Enif records what the model really used with this preset and backend, and plans with that measurement plus 5% next time. A changed preset gets its own measurement.

The budget uses total GPU memory, not free memory. Memory used by other programs on the same GPUs (another inference server, a desktop session) is not subtracted, so keep the GPUs dedicated to Enif or lower **Max loaded models**.

A model that is larger than the whole budget (typically because it offloads layers or experts to system RAM) may still load when nothing else is loaded; it then runs alone.

When the next model is actually started, Enif takes a fresh hardware reading first, so the launch plan sees the memory the evicted models just released.

### Queue length and timeout

The queue timeout covers the whole wait: time behind other requests plus the model load. Set it comfortably above the load time of your largest model, or requests that trigger a cold load will time out while the model is still starting. A timed-out request leaves the queue, but a load it already started continues and serves later requests.

**Max queued requests** protects the server from unbounded backlogs. When it is reached, new requests that would have to wait are refused immediately with `429`; requests for loaded models are still admitted, because they never enter the queue.

### Idle unload TTL

A background task checks every 15 seconds and unloads ready models that have no running requests, no waiting requests, and were last used at least `idle_ttl_secs` ago. The unload therefore happens up to about 15 seconds after the TTL. Use a short TTL on shared servers so idle models free GPU memory for others, and **Never** on a single-purpose server where the next request should never pay a cold load.

## Parallel slots inside llama-server

The scheduler decides *which models* are loaded. Inside one loaded model, `llama-server` decides how many requests it processes at the same time, using its parallel slots (`-np`). The two layers are independent:

- The scheduler admits any number of requests to a ready model. It does not limit requests per model.
- `llama-server` runs up to its slot count in parallel (with continuous batching, so the requests share each forward pass) and holds the rest in its own internal queue.

Requests waiting inside `llama-server` are not in Enif's queue: they do not count toward **Max queued requests**, do not time out by **Queue timeout**, and do not appear as queue time in the logs. They show up as a longer time to first token.

The load preset sets the slot count (**Parallel slots** in the preset studio, see [Load presets](presets.md)):

| Preset setting | Effect |
|---|---|
| Auto (default) | Enif does not pass `-np`; llama.cpp picks the slot count and shares one KV cache between the slots, so a single request can use the whole context. Enif plans memory as if there were 4 slots. |
| A fixed number | `-np N`. The context length is split between the slots, unless **Shared KV cache** (`--kv-unified`) is on. |
| Speculative decoding (MTP) on | Always one slot (`-np 1`): requests to this model run one at a time. |

More slots give more throughput when several clients use the same model, at the cost of KV cache memory (or context per request with a split cache). For a single user or a coding agent, one or two slots with the full context are usually better.

## What clients see

### Errors

| Situation | HTTP status | Error type (OpenAI format) | Message |
|---|---|---|---|
| Queue full | `429` | `rate_limit_error` | `The model queue is full (<n> requests waiting); retry later` |
| Waited longer than the queue timeout | `503` | `server_error` | `Timed out after <s>s waiting for model '<id>' to load` |
| The model failed to load | `503` | `server_error` | The load error, e.g. the last `llama-server` error lines |
| No eligible ready model for an empty name or `default` | `503` | `server_error` | `No ready model for {task}. Load a compatible model first.` |
| Unknown model | `404` | `model_not_found` | `Model '<name>' was not found in the Enif model library.` |
| Not loaded and JIT loading off | `404` | `model_not_found` | `Model '<id>' is not loaded. Load it in Enif or enable load-on-request.` |

Clients of `/v1/messages` get the same status codes in the Anthropic error format (`rate_limit_error` for 429, `overloaded_error` for 503, `not_found_error` for 404).

Enif does not retry these for the client, except that a [routing preset](providers-and-routing.md#routing-presets) moves on to its next target (and cluster mode fails over on worker `429`/`503` responses). Every `429` and `503` in this table carries a dynamic `Retry-After` header (clamped to `2–30s` based on queue depth and active load ETA), and clients that retry on these statuses ride out short bursts on their own.

### Queue time in logs and statistics

Every request that went through the queue records its queue time, including the model load:

- The **Live requests** table shows it in the **Queued** column.
- The **Statistics** page counts how many requests waited for a model swap and their average wait.
- For non-streamed responses, generation speed (tokens per second) is computed without the queue time. For streamed responses, **First token** is measured from the moment the request arrived, so it includes the queue time.

The server log (`RUST_LOG=enif_runtime=debug` for more detail) records the scheduler's decisions:

```text
Queued request for 'qwen3-30b-a3b' (3 waiting)
Unloading 'gemma-3-27b' to make room for 'qwen3-30b-a3b'
Scheduling load of 'qwen3-30b-a3b'
Idle TTL (1800s) reached for 'gemma-3-27b'; unloading to reclaim VRAM
```

## Prompt cache reuse on one server

A *prompt cache* lets a follow-up request skip processing the part of the prompt that is the same as in an earlier request. `llama-server` keeps the processed prompt (the KV cache) of each slot after a request ends. When the next request starts with the same text, only the new part is processed, so a long conversation's next turn starts answering almost immediately.

How this works with Enif:

- Enif forwards requests unchanged to `llama-server`, which reuses the cache by default (its `cache_prompt` request option defaults to on).
- With several slots, each slot holds its own cached prompt. `llama-server` gives a new request a slot whose cached prompt is similar enough to it (its `--slot-prompt-similarity` setting; Enif leaves llama.cpp's default). Two conversations on a two-slot model can therefore keep their caches side by side. More concurrent conversations than slots push each other out of the GPU cache.
- Conversations moved out of a slot can be kept in system RAM (**RAM for saved prompts**, `--cache-ram`) and restored later.
- Hybrid and sliding-window models (for example Qwen3-Next, Gemma 3, gpt-oss) can only restore their cache from checkpoints; Enif raises the checkpoint count to 64 for them.
- The cache lives in the `llama-server` process. Unloading the model, by a swap, the idle TTL or manually, discards it.

The cache settings are part of the load preset; see [Load presets](presets.md). For what clients should do to get cache hits, see [Clients](clients.md#prompt-caching-tips). With a cluster, follow-up turns are routed back to the server that holds the cache; see [Cluster](cluster.md#conversation-affinity).

Enif reads `llama-server`'s timing report for every request and records how many prompt tokens came from the cache. The **Statistics** page shows the prompt cache hit rate overall and per client.
