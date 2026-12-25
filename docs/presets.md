# Load presets, GPU memory planning and auto-tune

A load preset is the set of `llama-server` launch settings Enif uses when it starts a model: GPU layers, context length, KV cache type, batch sizes, MoE expert placement, speculative decoding and more. This page explains every preset field and when to change it, how Enif estimates GPU memory before a model loads, and how auto-tune measures settings for you.

Read this page when a model does not fit, loads slower or runs slower than you expect, or when you want a second configuration of the same model.

## Where presets live

Enif has three levels:

| Level | Applies to | Where to edit |
|---|---|---|
| Default preset | Every model that has no preset of its own | Web UI: **Hardware & Runtime → Load preset studio**, *Applies to: Default preset*. `config.toml`: `[default_preset]` |
| Per-model preset | One model id | Same studio with the model selected (or the sliders button on the Models page). `config.toml`: `[model_presets."<model id>"]` |
| Variant | A second name for the same model file, with its own per-model preset | Models page, copy button. See [Model variants](models.md#model-variants) |

A per-model preset is a complete copy, not a set of overrides. When you save a preset for a model, Enif stores every field for that model; later changes to the default preset no longer affect it. **Reset** in the studio deletes the model's own preset, so it falls back to the default again.

The desktop app has the same studio on its Hardware page. A few fields are only available in some places:

| Field | Web UI | Desktop app | `config.toml` / API |
|---|---|---|---|
| RoPE scaling mode | no | yes | yes |
| RoPE frequency base / scale | no | no | yes |
| MoE cache CPU share | no | yes | yes (also `enif load --moe-cache-cpu-share`) |
| Speculative decoding, default sampling, prompt cache, context warning, extra arguments | yes | no | yes |

### Saving presets through the API

Operators and admins can save presets with the management API (see [API reference](api.md)):

```bash
# Save a preset for one model (send "preset": null to reset it to the default)
curl -X POST http://<enif-host>:1234/api/presets \
  -H "Authorization: Bearer $ENIF_API_KEY" -H "Content-Type: application/json" \
  -d '{"model_id": "qwen3-30b-a3b", "preset": { "context_length": 32768, "flash_attention": true, "kv_cache_k": "q8_0", "kv_cache_v": "q8_0" }}'

# "model_id": null edits the default preset
```

Fields you leave out of the JSON take their built-in defaults (listed below), not the values of the currently saved preset. Send the whole preset when you change one field.

### One-off settings with `enif load`

`enif load` starts from the model's saved preset and applies its flags for that load only; nothing is saved:

```bash
enif load qwen3-30b-a3b --ctx 32768 --kv-quant q8_0 --moe-offload first-n --moe-cpu-layers 12
```

Available flags: `--gpu-layers`, `--ctx`, `--kv-quant` (sets K and V), `--no-flash-attention`, `--moe-offload auto|off|all-cpu|first-n`, `--moe-cpu-layers`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--moe-direct-io auto|on|off`. See [CLI reference](cli.md).

Requests that load a model on demand (through `/v1`) always use the saved preset.

### Example in `config.toml`

```toml
[default_preset]
context_length = 8192
flash_attention = true
kv_cache_k = "f16"
kv_cache_v = "f16"
batch_size = 2048
ubatch_size = 512
mmap = true
mlock = false
rope_scaling = "none"
split_mode = "layer"
embeddings = false
kv_unified = false
speculative = "off"
moe_offload = "auto"
moe_direct_io = "auto"
extra_args = []

[model_presets."unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q4_K_M"]
context_length = 65536
kv_cache_k = "q8_0"
kv_cache_v = "q8_0"
ubatch_size = 2048
batch_size = 2048
parallel_slots = 2
kv_unified = true
temperature = 0.7
top_p = 0.8
top_k = 20
min_p = 0.0
# ...the remaining fields take their defaults
```

Optional fields (`gpu_layers`, `threads`, `parallel_slots`, sampling values, `cache_reuse` and so on) are simply left out when they are "auto" or unset.

## Preset fields

The table lists every field with its `config.toml` name, default and the `llama-server` argument Enif passes. The sections after it explain when to change each one.

| Field | Default | `llama-server` argument |
|---|---|---|
| `gpu_layers` | unset (all layers) | `-ngl 999`, or `-ngl N`; always `-ngl 0` on the CPU backend |
| `context_length` | `8192` | `-c N` (512 to 1,048,576 tokens) |
| `flash_attention` | `true` | `-fa on` / `-fa off` |
| `kv_cache_k`, `kv_cache_v` | `f16` | `--cache-type-k` / `--cache-type-v` (only when not `f16`) |
| `batch_size` | `2048` | `-b N` (at least 64) |
| `ubatch_size` | `512` | `-ub N` (at least 32) |
| `threads` | unset | `-t N` when set |
| `mmap` | `true` | `--no-mmap` when off |
| `mlock` | `false` | `--mlock` when on |
| `rope_scaling` | `none` | `--rope-scaling linear\|yarn` |
| `rope_freq_base`, `rope_freq_scale` | unset | `--rope-freq-base`, `--rope-freq-scale` |
| `split_mode` | `layer` | `--split-mode layer\|row\|none` (always passed) |
| `tensor_split` | unset | `--tensor-split` |
| `embeddings` | `false` | `--embeddings` (always on for embedding models) |
| `parallel_slots` | unset (llama.cpp decides) | `-np N` when set |
| `kv_unified` | `false` | `--kv-unified` |
| `speculative` | `off` | `mtp`: `--spec-type draft-mtp` (+ `-md <draft>`, `-np 1`) |
| `spec_draft_max` | unset | `--spec-draft-n-max N` |
| `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repeat_penalty` | unset | `--temp`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--repeat-penalty` |
| `context_warning_above` | unset | none (UI warning only) |
| `cache_reuse` | unset | `--cache-reuse N` |
| `prompt_cache_ram_mib` | unset | `--cache-ram N` |
| `moe_offload` | `auto` | `-cmoe` or `-ncmoe N` (see [MoE](moe.md)) |
| `moe_cpu_layers` | unset | `N` for `-ncmoe` |
| `moe_cache_mib` | unset (auto) | `--moe-cache-mib N` |
| `moe_cache_cpu_share` | unset | `--moe-cache-cpu-share F` |
| `moe_direct_io` | `auto` | `LLAMA_MOE_CACHE_DIRECT_IO=1\|0` environment variable |
| `extra_args` | empty | appended verbatim at the end |

Enif always adds `-m <model>`, `--host 127.0.0.1`, a free local `--port`, `--alias <model id>` and `--metrics`, and `--mmproj <file>` when the model has a [vision projector](models.md#vision-projectors-mmproj).

### GPU layers

*GPU offload* in the studio. **All layers** (the default) passes `-ngl 999`, so llama.cpp puts every layer on the GPU. A number keeps the remaining layers on the CPU, which is slower but lets a dense model run when it does not fit.

Change it when a dense (non-MoE) model is larger than your GPU memory. Enif does not lower the layer count for you on dense models; the estimate in the studio tells you whether the model fits, and the desktop app also suggests a layer count ("offload 26/41 layers"). For mixture-of-experts models, leave GPU layers on **All** and let the [MoE plan](moe.md) move experts to system RAM instead. That is much faster than moving whole layers.

Setting GPU layers to `0` (or running the CPU backend) makes the model CPU-only and switches off MoE offloading.

### Context length and its memory cost

*Context length* (`-c`) is the maximum number of tokens the model can see at once: system prompt, conversation history, tool definitions and the reply. Coding agents and long documents need 32K to 128K; a chat assistant is fine with 8K to 16K.

The context costs GPU memory through the **KV cache**: for every token in the context, llama.cpp keeps the attention keys and values of every attention layer. The cost grows linearly with the context. For a typical 8B model (32 layers, 8 KV heads of 128 dimensions):

| Context | KV cache f16 | KV cache q8_0 |
|---|---:|---:|
| 8K | 1 GiB | 0.53 GiB |
| 32K | 4 GiB | 2.1 GiB |
| 128K | 16 GiB | 8.5 GiB |

Models with grouped-query attention, sliding windows, hybrid recurrent layers or compressed (MLA) attention need far less; Enif reads the real layout from the GGUF file (see [How the estimate works](#how-the-estimate-works)).

The studio warns in two cases:

- The context is longer than the length the model was trained for (from the GGUF header) and RoPE scaling is off. Quality usually drops beyond that length.
- The context is above the preset's **Context warning** limit (see below).

The `-c` value is the total for all parallel slots; see [Parallel slots](#parallel-slots-and-shared-kv-cache).

### Flash attention

On by default (`-fa on`). Flash attention computes attention in tiles, which is faster and uses less memory for long contexts. Turn it off only when a model or backend misbehaves with it. In llama.cpp a quantized V cache needs flash attention, so keep it on when you quantize the KV cache.

### KV cache quantization

*KV cache K / V* stores the keys and values in `f16` (default), `q8_0` or `q4_0`. Enif plans with 2, 1.0625 and 0.5625 bytes per value.

- `q8_0` roughly halves the KV cache with very little quality loss. It is the usual choice for long contexts.
- `q4_0` cuts it to about a quarter but can hurt quality, especially for the K cache. If you need it, try `q8_0` for K and `q4_0` for V first.

### Batch and micro-batch

`batch_size` (`-b`) is the largest number of prompt tokens llama.cpp submits in one step; `ubatch_size` (`-ub`) is the physical **micro-batch**, the number of tokens the GPU processes in one pass. A larger micro-batch speeds up prompt processing (prefill), especially when MoE experts live in system RAM, because each pass over the slow experts then handles more tokens. It also needs larger compute buffers.

Keep `batch_size` at least as large as `ubatch_size`. For MoE models with experts in RAM, try micro-batches of 2048 or 4096; [auto-tune](#auto-tune) measures this for you.

### CPU threads

Unset by default, which leaves the thread count to llama.cpp. Set it when the CPU does real work (CPU-only models, MoE experts in RAM, partial GPU offload) and you want to reserve cores for other programs. The physical core count is usually the best value; hyper-threads rarely help.

### mmap and mlock

- **mmap** (on by default) maps the model file into memory instead of reading it, so loading is fast and the operating system can share and evict pages. Turning it off (`--no-mmap`) reads the CPU-side weights into RAM up front. Leave it on unless you have a reason; with MoE experts in RAM, a mapped file lets the operating system keep the hot experts cached and drop cold ones under memory pressure.
- **mlock** (`--mlock`) pins the model in RAM so the operating system never swaps it out. Use it on a dedicated server with enough RAM when you see stalls after idle periods. It may need raised memory-lock limits for the service user.

### RoPE scaling

RoPE scaling stretches a model's position encoding to run beyond its trained context. Leave it at **Default (Model)** unless the model card tells you to use `linear` or `yarn` with specific values. `rope_freq_base` and `rope_freq_scale` are only settable in `config.toml` or through the API.

### Multi-GPU split

On servers with several GPUs, *Multi-GPU split* chooses how one model spreads across them:

- **Layer** (default): whole layers go to different GPUs. Works everywhere and is the usual choice.
- **Row**: individual weight matrices are split across GPUs. Can help with fast GPU interconnects; often slower otherwise.
- **Single**: the model runs on one GPU.

*Tensor split* sets proportions per GPU, for example `3,1` puts three quarters on the first GPU. Leave it empty for llama.cpp's default. When the MoE plan keeps the experts of the first N layers in RAM (`-ncmoe`) and you use layer split without your own proportions, Enif computes a per-GPU layer split that accounts for those lighter layers (see [MoE](moe.md#multi-gpu-split-with-expert-offloading)).

### Embeddings

Turns on llama.cpp's embedding endpoint (`--embeddings`) so the model can serve `/v1/embeddings`. Enif adds it automatically for models it recognizes as embedding models (see [Embedding models](models.md#embedding-models)); turn it on by hand only for a chat model you also want to use for embeddings.

### Parallel slots and shared KV cache

A **slot** is one request that `llama-server` processes at the same time as others. *Parallel slots*:

- **Auto** (the default) does not pass `-np`. llama.cpp then picks the slot count and shares one KV cache between the slots, so a single request can use the whole context. Enif plans memory as if there were 4 slots (this only matters for sliding-window and recurrent models).
- **A number** passes `-np N`. The context length is divided between the slots: with `-c 65536 -np 4`, each request gets 16,384 tokens. Turn on **Shared KV cache** (`--kv-unified`) to keep one cache that every slot can fill, so a single long request can still use all 65,536 tokens.

More slots do not multiply the KV cache: `-c` is the total, and llama.cpp divides it. Use a fixed number when several users or agents send requests to the same model at once and each request is short; keep **Auto** or turn on the shared cache when single requests can be long.

Speculative decoding always runs with one slot (see below).

### Speculative decoding (MTP)

Speculative decoding drafts several tokens ahead with a small, fast predictor and lets the main model check them in one pass. Accepted drafts give you several tokens for the price of one step; rejected drafts cost a little time. Enif supports **multi-token prediction (MTP)**: either a separate draft file (`mtp-*.gguf`, see [MTP drafts](models.md#mtp-draft-models)) or MTP heads built into the model file (the GGUF header's `nextn_predict_layers`).

Turn on **MTP** in the studio (`speculative = "mtp"`). Enif then passes:

```text
-np 1 [-md <draft file>] --spec-type draft-mtp [--spec-draft-n-max N]
```

- It runs **one request at a time** (`-np 1`), so use it for single-user setups such as a personal coding agent, not for a shared server with many parallel users.
- **Draft tokens** (`spec_draft_max`) caps the tokens drafted per step. Unset leaves llama.cpp's default (and Enif's automatic limits below). In the web UI, the **Automatic draft length** toggle keeps the value unset; turn it off to enter a number, which starts at 3.
- If the model has neither a draft file nor MTP heads, the setting has no effect and the model loads normally.

**Automatic limits with MoE experts in system RAM.** Every rejected draft costs a pass over the slow experts in RAM, so long drafts lose more than they gain there. Enif adapts automatically, based on where the [MoE plan](moe.md) puts the experts:

| Experts | What Enif does | Note on the Server page |
|---|---|---|
| All on the GPU | MTP as configured | none |
| Some in RAM (`-ncmoe`) | `--spec-draft-n-max 2 --spec-draft-p-min 0.7`: drafts of at most 2 tokens, only when the predictor is at least 70% confident | *MTP limited* |
| All in RAM (`-cmoe`) | MTP stays off; `-np` follows the preset again | *MTP off* |

If you set **Draft tokens** yourself, Enif uses your value with experts partly in RAM and adds no confidence threshold. If your extra arguments already contain `--spec-draft-p-min`, Enif does not add its own.

### Default sampling

Temperature, top-p, top-k, min-p, presence penalty and repeat penalty become `llama-server`'s defaults. Requests can still override every value. Set them to the model vendor's recommended values so clients that send no sampling parameters get good results. Empty fields leave the model's own defaults.

### Context warning

*Context warning* (`context_warning_above`) marks a context length above which a model, or a particular llama.cpp build, is known to slow down or lose quality. The studio shows a warning when the context is set above it. It changes nothing at load time.

### Prompt cache

llama.cpp keeps each conversation's processed prompt, so a follow-up turn only processes the new text. Enif adds three things on top:

- **Automatic cache checkpoints.** Hybrid models (attention mixed with recurrent or linear-attention layers, detected from `full_attention_interval`) and sliding-window models (detected from `attention.sliding_window`) keep a cache that cannot be cut back to an arbitrary position. llama.cpp then restores from checkpoints, and the default number runs out in long agent sessions. For these models Enif passes `--ctx-checkpoints 64` and shows *more cache checkpoints* on the Server page. If your extra arguments contain `--ctx-checkpoints`, your value wins.
- **Reuse after edits** (`cache_reuse`, `--cache-reuse N`). Reuses cached chunks of at least N tokens even when text earlier in the prompt changed. Off by default; 256 is a good starting value. Enif ignores it for hybrid and sliding-window models, whose cache cannot be shifted.
- **RAM for saved prompts** (`prompt_cache_ram_mib`, `--cache-ram N`). How much system RAM llama.cpp may use for prompt caches it moves out of the slots. Unset uses llama.cpp's default; the web UI starts at 8192 MiB when you set it by hand.

Clients that change the start of the prompt on every request (a timestamp in the system prompt, for example) defeat the cache whatever you set here; see [Clients](clients.md).

### MoE fields

These control where mixture-of-experts weights live. The short version:

| Field | Meaning |
|---|---|
| `moe_offload` | `auto` (Enif decides), `off`, `all_cpu` (`-cmoe`, every expert in RAM) or `first_n_layers` (`-ncmoe N`, experts of the first N layers in RAM) |
| `moe_cpu_layers` | N for `first_n_layers`; unset means all MoE layers |
| `moe_cache_mib` | GPU expert cache in MiB; unset sizes it automatically, `0` turns it off |
| `moe_cache_cpu_share` | Share (0.0 to 1.0) of expert cache misses computed on the CPU |
| `moe_direct_io` | `auto`, `force_on` or `force_off` for NVMe Direct I/O streaming of experts |

[Running MoE models larger than GPU memory](moe.md) explains how the automatic plan works and how to tune it.

### Multi-pod VRAM splitting (`rpc_servers`)

When a single model exceeds all GPUs on one machine, list one or more private-network `enif rpc-worker` addresses (`["10.0.0.2:50052", "10.0.0.3:50052"]`) in `rpc_servers`. Enif passes them to `llama-server --rpc` so layers and VRAM span all nodes. Enif scales planned VRAM across the node count (or uses `distributed_vram_mib` for heterogeneous clusters) and admits only this node's share in the local scheduler.

> **Security:** `llama.cpp` RPC has no authentication or encryption. Always bind RPC workers to a private network, VPN, or cluster interface (such as `ens1`), never the public internet. See [Cloud deployment](cloud-deployment.md#combining-multiple-pods-cluster-routing-vs---rpc).

### Apple Silicon MLX & multi-Mac distributed

On Apple Silicon Macs, native MLX directories (`config.json` + MLX-quantized `.safetensors`) run via `mlx_lm.server` with these preset controls:

- **`mlx_kv_bits`**: quantizes the MLX KV cache to save unified memory. It saves memory, not time: prompts are usually processed more slowly. Enabling `--kv-bits` also disables continuous batching inside `mlx_lm.server`, so concurrent requests are served one after another. Not every model can work with a quantized cache (gpt-oss, Gemma 2 and DeepSeek V3 cannot, for example), so Enif tries it once when it loads the model. If that works, the cache is quantized from the first token; add `--quantized-kv-start N` to the extra arguments to start later. If not, the model runs without quantization and its runtime log says *KV cache quantization is not supported by this model*. Vision models and models spread over several Macs are not tried: their cache is quantized from token 5,000 on, the default of `mlx_lm.server`.
- **`mlx_cache_limit_mib`**: calls `mx.set_cache_limit(...)` before starting the server so freed Metal buffers cannot grow into memory planned for other `llama.cpp` or ONNX models.
- **`mlx_distributed`**: launches `mlx.launch` across multiple Macs with `backend` (`auto`, `ring`, `jaccl`, `jaccl_ring`, or `mpi`), `strategy` (`pipeline` or `tensor`), `hosts` (IP addresses required for `ring`), or `hostfile` (required for `jaccl` / `jaccl-ring` RDMA setups).

### ONNX GPU vs CPU scheduling

For managed ONNX Runtime models:

- Tiny speech models (**tiny-voca**, **apptor-tiny-tts**) always run on the CPU with **0 VRAM and 0 GPU slots**, never evicting LLMs.
- GPU-capable families (**Kokoro-82M**, **Parakeet-TDT 0.6B v2/v3**) use CUDA or CoreML automatically when a GPU-enabled ONNX Runtime is installed (counting toward VRAM and GPU slots). Set GPU layers to `0` to keep them on the CPU with zero VRAM instead.

### Extra arguments

`extra_args` are passed to `llama-server` verbatim, after everything Enif generates. Each list entry is one argument; the web UI splits what you type at spaces, so you cannot enter a value that contains a space there (use `config.toml` or the API for that).

```toml
extra_args = ["--seed", "42", "-ot", "per_layer_token_embd\\.weight=CPU"]
```

Enif reads two kinds of extra arguments:

- `-ot` / `--override-tensor` rules that end in `=CPU` (for example `blk\.0\..*_exps=CPU`) are matched against the model's tensor names, and the matching tensors are subtracted from the planned GPU memory.
- `--ctx-checkpoints` and `--spec-draft-p-min` replace the values Enif would otherwise add.

**Who may set them:** extra arguments can make `llama-server` write files or bind other addresses, so only admins may change them. Operators can save presets and load models only when the extra arguments are unchanged from the saved preset; otherwise the request is refused with `403`. This applies to the studio, `POST /api/presets`, `/api/models/load`, `/enif/models/load` and applying auto-tune results. See [Security](security.md).

## GPU memory planning

Before a model loads, Enif estimates how much GPU memory it will take. The estimate decides:

- the **fit** badge on the Models page and in `enif ls` (*Fits in VRAM*, *Partial offload*, *NVMe streaming*, *Too large*),
- the **VRAM budget** bar in the preset studio,
- the automatic [MoE plan](moe.md),
- whether the scheduler can load a model next to the ones already loaded (see [Scheduling](scheduling.md)).

### How the estimate works

The estimate has three parts: weights, KV cache and compute buffers.

**Weights.** Enif reads the tensor table of the GGUF file, which lists every tensor's type and shape, so the weight size is exact. From it Enif subtracts:

- the input token embeddings (`token_embd.weight`), which llama.cpp keeps in host memory,
- tensors your extra arguments pin to the CPU with `--override-tensor <pattern>=CPU`.

For split GGUF files (several `-0000N-of-0000M` shards) the first shard's tensor table only covers part of the model, so Enif falls back to the combined file size.

**KV cache.** Enif follows the model's real attention layout:

- Per attention layer: KV heads × (key length × K bytes + value length × V bytes) × tokens. Head counts and key/value lengths come from the GGUF header; the bytes come from the KV cache types.
- **Hybrid models** (Qwen3-Next style, Jamba style) only reserve KV cache for their attention layers, taken from `full_attention_interval` (every N-th layer is attention) or from a per-layer KV head list. Their recurrent layers get a small fixed state per slot instead.
- **Sliding-window layers** (Gemma 2/3, Cohere 2 and others) only keep the window: window × slots + one micro-batch, capped at the context. When a GGUF stores the window but not which layers use it, Enif uses the architecture's known pattern (Gemma 3: one global layer in 6; Gemma 2: one in 2; Cohere 2: one in 4).
- **MLA models** (DeepSeek, GLM and similar) cache one compressed latent per layer: layers × context × (KV rank + RoPE dimensions) × K bytes.
- The context is counted once, not per slot.

Without GGUF metadata (for example when Enif estimates a Hugging Face file before downloading it), the KV cache is assumed to be 12% of the weights at 8K context, scaled with context and KV type.

**Compute buffers.** 384 MiB plus 4% of the GPU weights, for llama.cpp's scratch memory and runtime overhead.

**What the plan for a loaded model adds.** When a model actually loads, the plan shown on the Server page and used by the scheduler also includes:

- the vision **projector** (`mmproj`) file size,
- the **MTP draft** file plus 25% for its cache, when speculative decoding is on for that load,
- the MoE plan: with experts in RAM, only the GPU-resident part of the weights plus the expert cache counts.

**Learned sizes.** While a model runs, Enif measures how much GPU memory its `llama-server` process really uses (through `nvidia-smi` on NVIDIA, and through the kernel's DRM accounting for AMD and Intel GPUs on Linux). It stores the measurement per model, backend and exact preset in `vram-learned.json` in the data directory, and plans with that value plus 5% the next time the same model loads with the same preset. Changing any preset field starts over with the calculated estimate. Drivers that do not report per-process memory (for example on Windows with non-NVIDIA GPUs) never produce learned sizes.

### Fit levels

The fit badge compares the estimate with your hardware. The preset studio and the Models page use **total** GPU memory and the system RAM **available** at that moment, like the plan at load time does for RAM; `enif ls` uses **total** GPU memory and **total** RAM. The plan at load time uses the **free** GPU memory at that moment.

| Fit | Condition |
|---|---|
| Fits in VRAM | Weights + KV cache + compute fit in 95% of GPU memory |
| Partial offload | MoE model with experts planned in RAM: everything fits in 95% of GPU memory plus 85% of RAM. Dense model: it fits in GPU plus RAM with some layers on the CPU |
| NVMe streaming | MoE model whose experts do not fit in RAM, but whose dense part, KV cache and compute buffers do; experts stream from disk |
| Too large | Does not fit even with offloading |
| Unknown | Enif could not detect GPU memory or RAM |

The fit estimate ignores a fixed *GPU layers* number: it always describes the model with all layers on the GPU and the MoE plan applied.

The Discover tab in the web UI uses a quicker rule for files you have not downloaded (file size plus 15%), and `enif pull` uses the metadata-free estimate described above.

### The VRAM budget bar

With a model selected, the bottom of the preset studio shows the estimate for the settings you are editing, before you save:

- the bar and legend: **Weights**, **KV cache** and **Compute buffers**,
- the total needed against your GPU memory, and the fit badge,
- for MoE models with experts planned in RAM, an amber line such as *MoE plan: first 14 layers' experts in RAM (6.8 GiB)*.

The bar shows the requirement with every weight on the GPU; the amber line tells you how much of it the MoE plan keeps in system RAM instead. The bar does not include the projector or the MTP draft. Use it to compare settings quickly: switch the KV cache to `q8_0` or halve the context and watch the KV cache segment shrink.

### What the Server page shows

On the **Local Server** page, each loaded model shows:

- its GPU memory: the measured value when the driver reports it ("of 14.2 GiB planned"), otherwise Enif's plan,
- the plan breakdown: *Plan: weights 9.1 GiB · KV cache 2.1 GiB (q8_0) · compute 0.8 GiB*,
- *MoE offload* when the MoE plan keeps experts in RAM,
- **launch notes** for settings Enif changed on its own (hover for the explanation):
  - *MTP off*: all experts run from RAM, so speculative decoding was left off,
  - *MTP limited*: some experts run from RAM, so drafts were limited to 2 tokens at 70% confidence,
  - *more cache checkpoints*: hybrid or sliding-window model, `--ctx-checkpoints 64` was added.

`enif ps` prints the same planned memory and a summary such as `GPU: All · ctx 32768 · FA · KV:q8_0 · -ncmoe 14`.

## Auto-tune

Auto-tune finds faster load settings for one model by measuring them on your hardware. It loads the model several times with different settings, measures each, and lets you save the one you want as the model's preset.

### Running it

**Web UI & Desktop app:** open **Models → Auto-tune** (or click the **Auto-tune** gauge icon on a model row in **Library**, or **Auto-tune** in the **Presets** header), choose the model, and click **Start auto-tune**. The results table fills in as trials finish, with **Stop** to cancel early and **Apply** on each measured row.

**CLI** (against a running server; uses the local admin token on the same machine, or `--api-key`):

```bash
enif tune qwen3-30b-a3b                # run and follow it live (Ctrl+C stops the run)
enif tune qwen3-30b-a3b --apply best   # run, then save the best overall result
enif tune --status                     # show the current or last run
enif tune --stop                       # stop a running run
enif tune --apply 3                    # save result 3 of the last run
```

The model argument is a model id, its display name, or a part of the id that matches exactly one model. `--apply` takes `best` (or `overall`), `replies`, `prompts` or a result number.

**API:** `POST /api/tune` with `{"model_id": "..."}` starts a run (Operator), `GET /api/tune` returns the current or last run (or `null`), `DELETE /api/tune` stops it, and `POST /api/tune/apply` with `{"index": N}` (0-based) saves a result.

A run takes about 5 to 15 minutes, depending on the model's load time.

### What it tries

For **`llama.cpp` chat models** (embedding, reranking, speech, Whisper, ONNX, and Stable Diffusion models are rejected cleanly):

1. **Baseline:** the model's saved preset, as it is.
2. **Micro-batch sizes:** 512, 2048 and 4096 for MoE models; 512, 1024 and 2048 for dense models (the baseline's own size is skipped). The batch size is raised to at least the micro-batch.
3. **Flash attention & KV cache quantization:** enables Flash Attention (`-fa on`) if the best trial had it off, and tries `Q8_0`/`Q8_0` KV cache quantization from an `F16`/`F16` baseline when context length is at least 16K, the model is MoE, or partial GPU offload is active.
4. **Expert layers in RAM** (MoE models): scales layer steps with model depth (`max(2, block_count / 16)` and `max(4, block_count / 8)`) around `FirstNLayers(N)`, and steps down from `AllCpu` (`3/4` and `1/2` of `block_count`) on models with at least 4 layers.
5. **Expert cache & hot-expert pinning** (MoE models keeping experts in RAM): toggles the expert GPU LRU cache (off vs. a tenth of host experts, at least 512 MiB) and hot-expert pinning when supported by the active `llama-server` binary.
6. **MoE Direct I/O:** toggles `LLAMA_MOE_CACHE_DIRECT_IO` when offloading with an active GPU cache or pin.
7. **MTP speculative decoding:** toggles `SpeculativeMode::Mtp` vs. `Off` when the model has an `mtp-*.gguf` draft file or embedded MTP heads and experts are not all in RAM (`AllCpu`).

For **Apple Silicon MLX models** (macOS ARM64): sweeps unquantized (`Auto`), `8-bit`, and `4-bit` KV cache quantization against `mlx_lm.server` using streaming `/v1/chat/completions` (`model: "default_model"`) with distinct prompt seeds per run so prompt caching does not skew repeat measurements. Quantization mainly saves memory, so the unquantized setting often wins; the run shows how much speed a smaller cache costs. Settings that a model cannot use are listed as failed. Vision models are not offered, because the settings have no effect on them at these prompt lengths.

Every trial after the baseline builds on the best result so far, so the number of trials is only known as the run goes ("Measuring: 3 of about 7 done").

### How it measures

For each trial, Enif loads the model through the scheduler with the trial's preset, sends a short warm-up request, then runs two measurements straight against the model's `llama-server` (so they do not appear in the request log or statistics):

- **Prompt speed** on a synthetic prompt of up to 4,096 tokens (at most 60% of the free context; a context too short for 256 tokens fails the trial),
- **Reply speed** over 128 generated tokens (MLX: at least 64, because a model may still end its reply early),
- prompt caching off, temperature 0, best of two runs.

A trial that fails to load (for example out of memory) is listed with its error and the run continues.

### Reading the results

Each row shows the micro-batch, for MoE models where the experts ended up and the expert cache, and the prompt and reply speeds with the change against the baseline (the saved preset, or the first trial that worked if the baseline failed). Three rows are marked:

| Mark | Meaning |
|---|---|
| best overall | Highest geometric mean of both speeds relative to the baseline: a trial with 40% faster prompts and 5% slower replies beats one with 10% faster replies and slower prompts |
| fastest replies | Highest reply speed; pick it for chat and agents with short prompts |
| fastest prompts | Highest prompt speed; pick it for long documents, RAG and large tool definitions |

For MLX models a setting must be at least 5% faster than the saved preset to get a mark. Smaller differences are within the measurement noise, and the saved preset keeps the mark.

The CLI prints the same as lines:

```text
[2/7] micro-batch 2048, experts of 12 layers in RAM, expert cache off: prompts 1500 tok/s (+50%), replies 19.9 tok/s
```

### Applying a result

Click **Apply** on a row (or `enif tune --apply ...`) to save that trial's preset as the model's preset. It takes effect the next time the model loads; a loaded model keeps running with its current settings until it is unloaded or swapped out.

Trials from the micro-batch stage keep the baseline's MoE mode (for example **Auto**), so the plan can still adapt to free memory later. Trials from the expert stages save a fixed placement (`first_n_layers` with N, or `all_cpu`), which only stays right while the same amount of GPU memory is free.

Applying needs the Operator role; a preset with extra arguments different from the saved one needs Admin (see [Extra arguments](#extra-arguments)).

### Rules and limits

- **The server must be idle.** Auto-tune refuses to start while requests are running or queued, and stops as soon as other requests arrive (*Stopped because other requests arrived*). A request that arrives during a measurement is answered right away, with the settings of that trial. One that arrives while the model is being loaded or put back waits, if it names the model; requests without a model name need another loaded model meanwhile. Running requests finish before the model is unloaded. If one is still running after two minutes (or half the queue timeout, if that is shorter), the model stays loaded with the settings of the last trial, and the result says so. The scheduler may unload other idle models to make room for trials.
- **The model is put back** afterwards: reloaded with its saved preset if it was loaded before the run, otherwise unloaded. Other models it displaced are not reloaded; they load again on their next request.
- **One run at a time.** The status lives in memory and is gone after a server restart.
- **Scope.** Context length, threads and parallel slots stay as saved. Tune context length (up to 1M / `1,048,576` tokens with quick-picks, logarithmic slider, and direct entry) first, then run auto-tune.
- **Single-stream measurement.** Results describe one request at a time on a synthetic prompt; throughput with many parallel users can rank differently.
- **Variants tune separately.** Each variant has its own id and preset, so you can tune a long-context variant and a default variant of the same file independently.
