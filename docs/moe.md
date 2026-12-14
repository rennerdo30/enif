# Running MoE models larger than GPU memory

Mixture-of-experts (MoE) models such as Qwen3-30B-A3B, Qwen3-Coder-Next or gpt-oss-120b can run well even when they are much larger than your GPU memory, because only a small part of their weights is used for each token. This page explains why, how Enif decides where the expert weights go, which settings you can change, and what the benchmarks show.

Read it when an MoE model shows *Partial offload* or *NVMe streaming* on the Models page, or when you want more speed from one.

## Why MoE models can run with experts in system RAM

In a dense model, every weight takes part in every token. In an MoE model, each layer has many **experts** (small feed-forward networks, for example 128 or 512 of them) and a **router** that picks a few of them per token (for example 8). The rest of the layer (attention, router, shared experts) is always used; this is the **dense part**.

So a model like Qwen3-30B-A3B has about 30 billion parameters in total but only about 3 billion active per token. Most of its file is expert weights, and each token touches only a small fraction of them.

That changes the best way to split the model between GPU and CPU:

- **Naive layer offload** (fewer GPU layers) moves whole layers to the CPU, including their attention. Every token then runs a large part of the network on the CPU.
- **Expert offload** keeps the dense part of every layer on the GPU and moves only expert weights to system RAM. The CPU then only computes the few active experts of those layers per token, and the GPU keeps doing attention and everything else.

Expert offload is usually much faster, and it is what Enif does automatically. llama.cpp decides at load time which layers' experts stay in RAM (`-cmoe` / `-ncmoe`); it does not move individual experts between GPU and RAM while the model runs.

## The automatic MoE plan

Every MoE model's preset has an **MoE offload** mode (`moe_offload`). Enif detects MoE models from the GGUF header (`expert_count` greater than 1) and resolves the mode into a concrete plan each time the model loads.

| Mode | `config.toml` | What happens |
|---|---|---|
| Auto (default) | `auto` | Enif chooses: no offload, experts of the first N layers in RAM, or all experts in RAM |
| Off | `off` | No expert offloading; experts stay with their layers |
| All CPU | `all_cpu` | `-cmoe`: every routed expert in system RAM |
| First N | `first_n_layers` | `-ncmoe N`: the experts of the first N layers in RAM, with N from `moe_cpu_layers` (all MoE layers if unset) |

All modes turn into "no offload" for CPU-only loads (CPU backend, *GPU layers* `0`, or no GPU memory detected).

### How Auto decides

Enif plans with the GPU memory that is **free** when the model loads and the RAM that is available then. In the preset studio and on the Models page it previews the plan with total GPU memory and the RAM available at that moment, so the plan at load time can differ when other models or programs use GPU memory.

1. **Does it fit anyway?** If weights, KV cache and compute buffers fit in 95% of GPU memory, nothing is offloaded.
2. **Room for whole expert layers.** Enif computes the GPU headroom: 88% of GPU memory minus the dense weights, the KV cache and the compute buffers. It divides the expert weights evenly over the MoE layers (all layers except leading dense ones) to get the size of one layer's experts.
3. **Static layer pinning (`-ncmoe`).** If all of these hold:
   - the experts fit in RAM (they are not larger than 1.2× the available RAM),
   - the model has at least 4 MoE layers,
   - the headroom holds at least two layers' worth of experts,

   then Enif keeps as many expert layers on the GPU as fit in the headroom (minus an expert cache you set yourself, if any), at most all but one. If that is at least 20% of the MoE layers, the plan is `-ncmoe N` with N = MoE layers minus the layers kept on the GPU. Otherwise it falls back to `-cmoe`.
4. **Everything else** (experts larger than RAM, or too little headroom): `-cmoe`, and the remaining GPU memory goes to the expert cache.

Example: a 20 GiB MoE model with 41 MoE layers (about 19 GiB of it experts) on a 16 GiB GPU with 48 GiB RAM, 8K context. The dense part, KV cache and compute buffers take about 3 GiB, which leaves about 11 GiB of headroom. One layer's experts take about 0.46 GiB, so 24 layers fit, and Auto picks `-ncmoe 17`: the experts of the first 17 layers in RAM, the other 24 layers entirely on the GPU.

Expert sizes come from the GGUF tensor table (tensors whose names contain `_exps`), so they are exact for single-file models. For split GGUF files, Enif estimates the expert share from the header's layer and expert sizes.

The plan appears:

- in the preset studio below the VRAM budget, for example *MoE plan: first 17 layers' experts in RAM (7.85 GiB)*,
- on the Server page as *MoE offload* on the loaded model,
- in `enif ps`, for example `-ncmoe 17` or `-cmoe · cache 6144 MiB`,
- in the server log line when the model starts (`MoE: -ncmoe 17`).

### Multi-GPU split with expert offloading

With `-ncmoe N`, the first N layers are much lighter on the GPU because their experts live in RAM. An even layer split across several GPUs would leave the first GPU half empty. When all of these are true, Enif computes its own `--tensor-split`:

- the plan is `-ncmoe N`,
- the preset's split mode is **Layer** and *Tensor split* is empty,
- there are at least two discrete GPUs,
- the model is a single GGUF file (so per-layer sizes are known).

Enif then assigns layers in order, weighing each layer's real GPU bytes (dense part, plus experts for layers that keep them) against each GPU's free memory, and passes the resulting layer counts, for example `--tensor-split 18,12,11`. Your own *Tensor split* always wins.

## The expert cache

When experts live in RAM, llama.cpp can keep recently used experts in a GPU cache, so that experts the router picks often run on the GPU instead of the CPU.

| Field | `llama-server` | Meaning |
|---|---|---|
| MoE VRAM cache (`moe_cache_mib`) | `--moe-cache-mib N` | Dynamic LRU cache size in MiB. Unset = automatic, `0` = off |
| MoE CPU share (`moe_cache_cpu_share`) | `--moe-cache-cpu-share F` | Share (0.0 to 1.0) of cache misses computed on the CPU instead of uploaded to the GPU. Only passed when the cache is on. When left on Auto, Enif defaults to `0.95` for small caches (< 40% of offloaded experts) on discrete non-CUDA GPUs (Vulkan/ROCm) to prevent PCIe thrashing; CUDA (in-graph) and Apple Silicon Metal (unified memory, no PCIe copy) stay at `0.0` |
| MoE hot-expert pin (`moe_pin_mib`) | `--moe-pin-mib N` | Permanently pin the busiest offloaded experts in VRAM (additive with `moe_cache_mib`; requires the Enif `llama.cpp` fork). Leaving `moe_cache_mib` on Auto keeps the dynamic cache off (`0`) for zero-sync pure pinning. On Apple Silicon / ARM64, Enif automatically adds `--no-repack` whenever the MoE cache or pinning is active so ARM64 `CPU_REPACK` does not disable them |
| Pin warmup tokens (`moe_pin_warmup`) | `--moe-pin-warmup N` | Tokens observed (prefill + decode) before locking online-learned hot experts when no saved profile exists yet (default 256) |
| Record expert profile (`moe_expert_stats`) | `--moe-expert-stats <file>` | Saves per-layer expert routing counts under `<data dir>/moe-stats/<model>.txt` (enabled automatically whenever `moe_pin_mib > 0`), so subsequent loads preload hot experts immediately via `--moe-pin` |

Automatic sizing:

- With `-ncmoe` (static layer pinning): **no cache**. On models with many experts (256 to 512), a cache of a few GiB holds too small a slice of the active experts; uploading misses every token without a high CPU share is slower than computing the offloaded layers on the CPU.
- With `-cmoe`: when `moe_pin_mib > 0` and `moe_cache_mib` is Auto, dynamic cache stays `0` (pure zero-sync pinning). Otherwise, three quarters of the GPU memory left after the dense part, KV cache, compute buffers and any pin budget (planned against 88% of GPU memory), at most 85% of the expert weights in RAM, rounded down to 256 MiB steps. Below 256 MiB the cache stays off.

A value you set is used whenever experts are offloaded, and Auto also subtracts both cache and pin budgets from the room for static layers.

Enif probes `llama-server --help` once per binary to check whether `--moe-pin-mib` and `--moe-expert-stats` are supported. Official upstream `llama.cpp` builds skip those flags safely (with a *pinning skipped* note on the loaded model) instead of failing at startup.

## NVMe direct I/O streaming

When the experts are larger than your RAM, they cannot all stay in memory and have to be read from disk as the router needs them. *MoE direct I/O* (`moe_direct_io`) controls how:

| Mode | Effect |
|---|---|
| Auto (default) | Enif sets nothing and leaves the choice to llama.cpp. Enif's plan assumes it switches to direct I/O when the experts in RAM exceed about 1.2× the free RAM |
| Force on | `LLAMA_MOE_CACHE_DIRECT_IO=1`: read experts with direct I/O, bypassing the OS page cache |
| Force off | `LLAMA_MOE_CACHE_DIRECT_IO=0`: use the normal memory-mapped file, so the OS page cache keeps hot experts |

When Enif expects streaming, the fit badge shows *NVMe streaming* (the dense part, KV cache and compute buffers fit in GPU memory plus RAM, the experts do not). Put such models on a fast NVMe drive; speeds are low either way (see the gpt-oss-120b results below). In the benchmarks, direct I/O sped up prompt processing and normal mmap gave faster replies.

## MTP with offloaded experts

[Speculative decoding with MTP](presets.md#speculative-decoding-mtp) checks drafted tokens in one pass of the main model. With experts in RAM, every rejected draft still costs a pass over the slow experts, so Enif adapts automatically:

- **Some experts in RAM** (`-ncmoe`): drafts are limited to 2 tokens with at least 70% confidence (`--spec-draft-n-max 2 --spec-draft-p-min 0.7`). The Server page shows *MTP limited*. A draft length you set in the preset replaces this.
- **All experts in RAM** (`-cmoe`): MTP stays off. The Server page shows *MTP off*.

The decision follows the plan resolved at load time, so the same preset can run MTP normally on an idle GPU and limited when other models take memory.

## Tuning guidance

Start with **Auto** and the default preset, then:

1. **Size the context and KV cache first.** The KV cache competes with experts for GPU memory. A `q8_0` KV cache or a shorter context frees room for more expert layers on the GPU. See [Context length](presets.md#context-length-and-its-memory-cost).
2. **Raise the micro-batch.** With experts in RAM, each pass over them is expensive, so processing more prompt tokens per pass speeds up prefill a lot. Try `ubatch_size` 2048 or 4096 (with `batch_size` at least as large). This costs some GPU memory for compute buffers.
3. **Run [auto-tune](presets.md#auto-tune).** For MoE models it tries micro-batches of 512, 2048 and 4096, then two fewer and two or four more expert layers in RAM around the best placement, then the expert cache switched (off if the best trial used one, otherwise a real cache of a tenth of the expert weights in RAM, at least 512 MiB), and—when running the Enif `llama.cpp` fork—hot-expert pinning. Apply the result that matches your workload: *fastest replies* for chat, *fastest prompts* for long documents and agents with large contexts.
4. **Pin a placement when memory is predictable.** On a dedicated server where the model always loads into the same free memory, a fixed `first_n_layers` from auto-tune avoids surprises. On a desktop where other programs use GPU memory, keep **Auto** so the plan adapts.
5. **Leave the expert cache off with `-ncmoe`** unless measurements show a gain; the benchmarks found small caches harmful on models with many experts.
6. **Watch the Server page.** The measured GPU memory and the *MoE offload* and *MTP* notes tell you what was actually launched. After the first run, Enif plans with the measured size.

For [variants](models.md#model-variants), a common setup is a default variant with a moderate context and more expert layers on the GPU, plus a long-context variant with a `q8_0` KV cache and more experts in RAM.

## Benchmarks

The following measurements compare offload strategies for three MoE models that are all larger than a 16 GiB GPU (1.24× to 3.65× its memory), the largest also larger than the free RAM. Setup: 16 GiB GPU on the Vulkan backend, desktop CPU, 64 GiB DDR5, llama.cpp b13070, `-fa on -c 4096 --temp 0 --seed 42`, single stream.

### Qwen4-35B-A3B (UD-IQ1_S, 19.8 GiB, 1.24× GPU memory, 41 layers, 256 experts × 8 active)

| Strategy | Load | Prefill | Decode |
|---|---:|---:|---:|
| Naive layer offload (`-ngl 26`) | 3.0 s | 90.82 tok/s | 41.53 tok/s |
| `-cmoe` (cache 0) | 1.5 s | 48.37 tok/s | 37.20 tok/s |
| `-cmoe` + `--moe-cache-mib 10240` | 2.5 s | 47.44 tok/s | 33.08 tok/s |
| `-cmoe` + `--moe-cache-mib 10240` + direct I/O | 2.6 s | 47.50 tok/s | 24.45 tok/s |
| `-ncmoe 20` (cache 0, 21 layers on GPU) | 2.9 s | 90.03 tok/s | 56.63 tok/s |
| `-ncmoe 16` (cache 0, 25 layers on GPU) | 3.1 s | 109.26 tok/s | 62.01 tok/s |
| `-ncmoe 14` + `--moe-cache-mib 1024` (27 layers on GPU) | 3.4 s | **126.94 tok/s** | **65.16 tok/s** |

### Qwen3-Coder-Next (Q4_K_M, 45.2 GiB, 2.82× GPU memory, 48 layers, 512 experts × 10 active)

| Strategy | Load | Prefill | Decode |
|---|---:|---:|---:|
| Naive layer offload (`-ngl 12`) | 65.8 s | 1.66 tok/s | 6.29 tok/s |
| `-cmoe` (cache 0) | 41.4 s | 1.89 tok/s | 8.04 tok/s |
| `-cmoe` + `--moe-cache-mib 4096` | 48.8 s | 2.64 tok/s | 1.59 tok/s |
| `-ncmoe 37` + `--moe-cache-mib 1024` | 67.7 s | **3.22 tok/s** | 1.21 tok/s |
| `-ncmoe 36` (cache 0, 12 layers on GPU) | 68.4 s | 1.62 tok/s | **8.44 tok/s** |

### gpt-oss-120b (Q4_K_M, 58.5 GiB, 3.65× GPU memory, 36 layers, 128 experts × 4 active, larger than free RAM)

| Strategy | Load | Prefill | Decode |
|---|---:|---:|---:|
| Naive layer offload (`-ngl 7`) | 104.3 s | 0.88 tok/s | **3.89 tok/s** |
| `-ncmoe 30` (cache 0, 6 layers on GPU) | 84.5 s | 0.89 tok/s | 2.22 tok/s |
| `-cmoe` + `--moe-cache-mib 4096` (direct I/O off, mmap) | 86.3 s | 0.79 tok/s | 1.76 tok/s |
| `-cmoe` (cache 0) | 81.2 s | 0.74 tok/s | 1.45 tok/s |
| `-cmoe` + `--moe-cache-mib 4096` (direct I/O on) | 80.9 s | **1.32 tok/s** | 1.21 tok/s |

### Takeaways

- **Static layer pinning wins when the experts fit in RAM.** Keeping 25 to 27 of Qwen4-35B-A3B's layers fully on the GPU reached 65.2 tok/s decode, 57% faster than naive layer offload, with 40% faster prefill. On Qwen3-Coder-Next, `-ncmoe 36` reached 8.44 tok/s, 34% faster than naive offload. This is why Auto prefers `-ncmoe` for RAM-resident experts.
- **Small expert caches hurt on models with many experts.** On Qwen3-Coder-Next (512 experts), a 1 to 4 GiB GPU cache held too small a slice of the active experts: decode fell from 8.44 to 1.21 tok/s because of cache-miss uploads on every token. Computing offloaded layers on the CPU (cache 0) avoids that. This is why Auto uses no cache with `-ncmoe` and sizes one only for `-cmoe`.
- **Direct I/O versus mmap when the model exceeds RAM.** On gpt-oss-120b, direct I/O sped up prefill by 67% (1.32 versus 0.79 tok/s), while mmap kept hot pages in the OS cache for 45% faster decode (1.76 versus 1.21 tok/s). Choose with *MoE direct I/O* in the preset or `enif load --moe-direct-io on|off`.
- **Very large models are slow in any configuration.** When the experts do not fit in RAM, expect low single-digit tokens per second. More RAM helps more than any setting.
