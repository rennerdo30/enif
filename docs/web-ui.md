# Web UI

This page walks through the browser management UI page by page: what each page shows, what you can do there, and which role you need. Use it when you manage a headless server from the browser, or when you want features the desktop app does not have, such as statistics, cluster, providers, routing, users and API keys.

The web UI is built into every `enif` binary. Whenever the gateway runs with `web.enabled = true` (the default), it serves the UI at the root of the same address as the API, for example `http://127.0.0.1:1234/` next to `http://127.0.0.1:1234/v1`. This is true for `enif serve` and for the [desktop app](desktop.md), which runs the same server inside it.

## Contents

- [Signing in and first-run setup](#signing-in-and-first-run-setup)
- [Layout and navigation](#layout-and-navigation)
- [Roles: who can do what](#roles-who-can-do-what)
- [Local Server](#local-server)
- [Statistics](#statistics)
- [Cluster](#cluster)
- [Routing](#routing)
- [Providers](#providers)
- [Models](#models)
- [Presets](#presets)
- [Hardware & Runtime](#hardware--runtime)
- [Playground](#playground)
- [Settings](#settings)
- [Users & API keys](#users--api-keys)
- [Your account](#your-account)
- [Theme and text size](#theme-and-text-size)

## Signing in and first-run setup

### Before the first account exists

A fresh server has no accounts. In that state:

- A browser on the server itself (a direct loopback connection, not through a reverse proxy) gets full admin access without signing in. The sidebar shows **Local access**, and an amber banner says *"No accounts exist yet. Anyone on this machine has full admin access, and nobody can sign in remotely."* with a **Create admin account** button.
- A browser on another machine sees the **Create the admin account** form and must enter the **Setup token**. `enif serve` prints this one-time token at startup and writes it to the log:

  ```bash
  journalctl -u enif | grep -i "setup token"   # systemd install
  docker logs enif 2>&1 | grep -i "setup token" # container
  ```

The setup form asks for a username (pre-filled with `admin`), a password of at least 8 characters and the confirmation. **Create account and sign in** creates the first account as an administrator and signs you in. You can also create it from a shell on the server with `enif user add <name> --role admin`; see [Security](security.md) and [CLI](cli.md).

Local access never covers `/v1`: if you require API keys for inference, the Playground and other clients still need a key, even on the server itself.

### The sign-in page

Once an account exists, the **Sign in** page offers the methods an administrator has enabled under [Settings → Sign-in methods](#sign-in-methods):

| What you see | When |
|---|---|
| **Username** and **Password** fields | Local accounts are enabled |
| **Continue with *name*** button | Single sign-on (OpenID Connect) is enabled; the button label comes from the settings |
| "This server signs you in through your organization's proxy…" | Only reverse proxy authentication is enabled; open Enif through the proxy address |
| "No sign-in method is enabled…" | Every method is off; fix it in `config.toml` or with the `enif` CLI |

Errors from single sign-on (for example a group that is not allowed) come back to the sign-in page as a message. A session lasts **Session lifetime (hours)** from Settings (168 hours by default). **Sign out** is the arrow icon next to your name at the bottom of the sidebar.

## Layout and navigation

The sidebar groups the pages:

| Group | Pages |
|---|---|
| **Hosting** | Local Server, Statistics, Cluster, Routing, Providers, Models, Presets, Hardware & Runtime |
| **Utility** | Playground |
| **Administration** (admins only) | Settings, Users & API keys |

Small counters next to the page names give you state at a glance: the number of ready models on **Local Server**, online worker nodes on **Cluster** (when load balancing is on), and active downloads on **Models**.

The bottom of the sidebar shows the **Runtime** (active backend and llama.cpp build, or *Not installed*), your main GPU, the Enif version, and your name and role.

The top bar shows:

- the gateway status (**Serving**, **Stopped** or **Error**) and its address,
- an amber badge such as *"3 requests queued"* while requests wait for a model swap,
- **VRAM** and **RAM** meters (on wide windows; they turn amber above 80 % and red above 92 %),
- the text-size button and the theme button (see [Theme and text size](#theme-and-text-size)).

Every page is a plain URL (`/stats`, `/models`, `/presets?preset=<model-id>`, `/hardware`, …), so you can bookmark pages and use the browser's back button. The UI updates live through a server-sent event stream; you do not need to reload. Actions report success or failure as short toasts in the corner.

## Roles: who can do what

Every account has one of three roles. The server enforces them on every API call; the UI hides or disables controls you cannot use.

| Role | Summary |
|---|---|
| **Viewer** | Sees models, telemetry and request logs. |
| **Operator** | Viewer rights plus loading models, downloads, load presets, auto-tune and the playground. |
| **Admin** | Full control, including settings, runtime installs, cluster, providers, routing, variants, users and API keys. |

Detailed permissions per page:

| Page and action | Viewer | Operator | Admin |
|---|:-:|:-:|:-:|
| See Local Server, Statistics, Cluster, Routing, Providers, Models library, Downloads, Presets, Hardware & Runtime | yes | yes | yes |
| Load and unload models, clear the live request log | | yes | yes |
| Search Hugging Face (Discover), start, pause, resume, cancel and clear downloads, rescan model folders | | yes | yes |
| Save or reset load presets, run, stop and apply auto-tune | | yes | yes |
| Use the Playground (run inference with your session) | | yes | yes |
| Clear statistics | | | yes |
| Turn load balancing on or off, add, pause and remove cluster nodes | | | yes |
| Add, edit and remove providers and routing presets | | | yes |
| Import a GGUF by path, create and remove model variants | | | yes |
| Install, update, pin and roll back the llama.cpp runtime | | | yes |
| Settings, Users & API keys | | | yes |

Viewers who open the Playground see *"Viewers cannot run inference. Ask an administrator for the operator role."* Non-admins who open `/settings` or `/access` directly land on Local Server instead.

API keys have scopes that map onto the same roles, plus an **Inference only** scope for `/v1` clients; see [Users & API keys](#users--api-keys) and [Security](security.md).

## Local Server

![Example dashboard with GPU memory, placement, checks and live requests](images/web.webp)

The memory panel breaks down usage by GPU. Driver measurements take precedence over planned CUDA placement. When the driver cannot identify a device, Enif leaves the allocation unattributed. Each resident model shows its placement reason, available performance measurements and the latest check. Configure [automatic scheduling](scheduling.md#automatic-scheduling) in Settings.

The landing page (`/`). It answers "is the server up, what is loaded, how fast is it, and what is happening right now".

### Header and key numbers

The header reads *"Local server · OpenAI-compatible API"*, shows **Serving** or **Stopped**, and the `/v1` endpoint with a copy button. If the gateway failed to start, the error appears below it (for example a port that is already in use).

Four numbers sit on the right:

| Number | Meaning |
|---|---|
| **Models loaded** | Ready models / the **Max loaded models** limit |
| **Throughput** | Average generation speed (tokens per second) of the last 20 requests |
| **First token** | Median time to first token of the last 20 requests, in ms |
| **Requests** *served*, or **Queue** *waiting* | Requests served by the loaded models; replaced by the number of waiting requests (in amber) while the queue is not empty |

### Models in memory

The subtitle shows how many of the allowed slots are used (*"2 of 4 slots"*).

**GPU memory bar.** One coloured segment per loaded model, a grey **Other apps** segment for memory used by processes outside Enif (other model servers, desktops, games), and free space. A thin marker shows the **Scheduler VRAM budget**, the amount the scheduler plans with. Below the bar, a legend lists each model's size and a summary such as *"21.3 GiB of 24.0 GiB used · 2.7 GiB free"*. Servers with several discrete GPUs also get one meter per GPU (named per row only when the cards differ).

Each model's size is **measured** by the GPU driver when possible (NVIDIA, and AMD or Intel on Linux) and otherwise Enif's **planned** estimate. Hover the number to see which one you are looking at; measured values also show *"of X planned"*. "Other apps" is only shown when every model's usage is measured, because planned figures can be larger than what is really used.

**Queue notices.** While requests wait for a model that does not fit next to the loaded ones, an amber line per model says *"2 requests waiting for qwen3-30b-a3b"* with the oldest wait time. See [Scheduling](scheduling.md) for how swaps are decided.

**Model rows.** Each loaded model shows:

- its name and a phase badge: **Ready**, **N running**, **Loading**, **Unloading**, **Finishing requests** (draining before an unload) or **Error** (with the error text),
- `ctx` (context length), **all layers on GPU** or **N layers on GPU**, **MoE offload** when experts run from system RAM, and the number of requests served,
- launch notes with a dotted underline; hover for the explanation:
  - **MTP off**: all experts run from system RAM, where speculative drafts cost more time than they save.
  - **MTP limited**: some experts run from system RAM, so drafts are kept to 2 tokens with at least 70 % confidence.
  - **more cache checkpoints**: a hybrid or sliding-window model got extra prompt-cache checkpoints so follow-up turns reuse the cache.
- a **Plan** line: weights, KV cache (with its quantization, for example `q8_0`) and compute buffers. The KV cache is the memory that holds the conversation the model has already processed.
- amber context warnings when the context is longer than the model was trained for, or above the preset's own warning limit (see [Load presets](presets.md)),
- the GPU memory it uses, its backend and the local port of its `llama-server` process.

Operators get an eject button per model, **Unload all** in the card header, and a **Model to load** picker with **Load** at the bottom. When nothing is loaded, the card explains whether models load automatically on request (JIT loading on) or must be loaded by hand.

### Connect

Copy-ready snippets for **curl**, **Python** (OpenAI SDK) and **Open WebUI**, filled in with this server's address and a model that is loaded (or the first in the library). The address uses the host name you opened the UI with, so a snippet copied from `http://gpu-server-1:1234/` points at `gpu-server-1`, not `127.0.0.1`.

The hint below the snippet tells you whether `/v1` needs a key. While it does not, any value works in the key field (clients that insist on a key can send a placeholder). If it does, the snippets expect an Enif key with the **Inference only** scope (create one under [Users & API keys](#users--api-keys)). More clients are covered in [Clients](clients.md).

### Throughput

A line chart of the generation speed of recent successful requests (tokens per second per request), with the average. It fills in as requests complete.

### Live requests

The most recent `/v1` requests with timing and token counts. The server keeps the last 250 in memory (they are cleared on restart); the table shows up to 60 at a time.

| Column | Meaning |
|---|---|
| **Time** | When the request started |
| **Status** | HTTP status; green below 400, amber for 429 (queue full) and 503 (queue timeout or unavailable), red for other errors |
| **Endpoint** | For example `/v1/chat/completions` |
| **Model** | The model name the client asked for |
| **Node** | Which cluster node served it (only shown when cluster nodes served requests) |
| **Queued** | Time spent waiting for a model swap |
| **First token**, **Speed**, **Tokens** | Time to first token, generation speed, prompt → completion tokens |

Type in **Filter by model or endpoint** to narrow the list (it also matches node names). Click a row to see its details on the right: method, path, an **SSE** badge for streaming requests, status, **Duration**, **Queued**, the error message if any, and short previews of the **Prompt** and **Response**. Operators can **Clear** the list. For long-term numbers, use [Statistics](#statistics).

**Scheduling history** on Local Server lists up to 100 recent queue, startup and eviction events. It resets when Enif restarts.

## Statistics

Filter by exact model, client or server name and click **Apply filters**. **Export CSV** downloads all matching models and their estimated costs. GPU readings always describe the whole host. Audio time and the ratio of request time to audio time count only responses reporting a duration. Image counts use the returned images. **Fallback attempts** counts additional targets tried within a request. Open a live request to inspect its target sequence.

`/stats` shows every `/v1` request over time, kept across restarts in hourly totals for 90 days. Use it to see who uses the server, which models are slow or failing, and whether prompt caching works. The page refreshes every 15 seconds.

### Time range

Pick **24 hours**, **7 days**, **30 days** or **90 days**. Admins also get **Clear statistics**, which deletes all usage statistics after a confirmation.

### Totals

| Tile | Shows |
|---|---|
| **Requests** | Request count and the share that failed (red above 5 %) |
| **Tokens** | Total tokens, split into input and output |
| **Prompt cache hits** | Share of prompt tokens served from a cache and how many tokens were reused, or *Not reported* when no backend reported cache data |
| **Response time** | Median request duration, with the 95th percentile (p95) below |
| **First token** | Median time to first token, with p95 |
| **Generation speed** | Average output tokens per second, with the average prefill (prompt processing) speed below |

A line below the tiles appears when it has something to say: the **Estimated cost** of provider requests (when model prices are known) and how many requests waited for a model swap, with the average wait.

### Charts

Two stacked bar charts over the selected range: **Requests** (succeeded and failed) and **Tokens** (input and output). Each bar covers 1 hour in the 24-hour range, 6 hours in the 7-day range and 1 day in the 30- and 90-day ranges.

### GPU utilization

Tracked automatically while Enif runs and persisted across restarts in hourly aggregates for 90 days (plus minute-by-minute history for the last hour in memory). Shows a summary card per GPU with average and peak load, VRAM use, temperature and power (whichever the driver reports), and a time-series chart that switches between **Load**, **VRAM**, **Temp** and **Power**. In the 24-hour range, switch between **Last hour** (per-minute) and **24 hours** (hourly). On multi-GPU servers, click a GPU card to focus that GPU with its average and peak lines, or click it again to compare all GPUs together. GPU history still appears even when no `/v1` requests ran in the selected range.

### Breakdowns

Four tables, each with the top 8 entries:

- **By model**: the model name clients asked for (shortened to the last path segment; hover for the full id).
- **By client**: the account that sent the request, `key:<name>` for named API keys, or the client's IP address for requests without credentials.
- **By server**: *This server*, a cluster node or an external provider.
- **By routing preset**, or **By endpoint** when no routing preset was used in the range.

Columns: **Requests**, **Tokens**, **Cache** (prompt cache hit rate, shown when reported), **p95** response time, **Failed** share (red above 5 %) and **Cost** (when any row has a cost).

**Low cache hit flag.** In **By client**, a cache value turns amber when a client with at least 20 requests got fewer than 10 % of its prompt tokens from the cache. That usually means the client changes the start of its prompt on every request, so the model processes the whole prompt from scratch each time. Hover the value for the explanation; [Clients](clients.md) lists known causes and fixes.

### Recent failures

The latest failed requests with **Time**, **Status**, **Model**, **Client** and the **Error** message. Badges in the header count failures per status code in the range (for example `503 × 4`). The failure list itself is kept in memory, so it starts empty after a restart while the counts survive.

## Cluster

![Example cluster with a worker and selected model transfers](images/cluster.webp)

Admins can enable **Accept model copies** on the destination and choose which models the master should send under **Automatic model copies**. See [setup and transfer behavior](cluster.md#automatic-model-copies).

`/cluster` lets one Enif server spread `/v1` requests over several Enif servers. Everyone can see it; only admins can change it. The full guide is [Cluster](cluster.md).

### Cluster settings

- **Load-balance across nodes**: each request goes to the node where its model is loaded, or where it fits with the least waiting.
- **Also run models on this server**: turn off when this server only routes and has no suitable GPU (available while load balancing is on). When it is off, the *This server* row is dimmed.
- **Allow worker self-registration**: opt-in toggle allowing private-network workers (such as RunPod Instant Clusters) to register via `POST /api/cluster/register` with an Operator or Admin API key.

With nodes added but load balancing off, an amber note says requests run on this server only.

### Nodes table

The first row is always *This server*, followed by every worker:

| Column | Shows |
|---|---|
| **Node** | Name and address |
| **Status** | **Online**, **Offline**, **Key rejected**, **Paused** or **Connecting**, with the last error |
| **GPUs** | For example `3× RTX 3090`, or *CPU only* |
| **GPU memory** | Used / total, with a meter (amber above 90 %) |
| **Loaded models** | Up to three model badges (amber while not ready) plus a count, and how many models the node offers |
| **Requests** | Running and queued requests, or *Idle* |
| **Tools** | Installed conversion and quantization capability chips reported by the node |
| **Ping** | Round-trip time of the last status poll |

Admins can **Pause** or **Resume** a node (a paused node gets no requests) and remove it with the bin icon.

### Adding a node

**Add node** opens a form:

1. **Name**: how the node appears in tables, logs and statistics, for example `gpu-server-2`.
2. **Address**: the worker's Enif server, for example `http://gpu-server-2:1234`.
3. **Worker API key**: an **Operator**-scope key created on the worker under Users & API keys.

**Test connection** checks the address and key and reports the worker's GPUs, GPU memory and number of models. **Add node** saves it. The info box at the bottom of the page, *How routing works*, summarises the node selection rules.

## Routing

Add conditions to a rule to require all of them together. The simulator tests the saved configuration with a sample JSON request and returns the matching rule number, targets and effective settings. It does not run inference.

`/routing` manages routing presets: model names that clients can use, for which Enif picks the actual target. Everyone can read them; only admins can edit. Background and examples are in [Providers and routing](providers-and-routing.md).

**Add preset** adds an empty card. Your edits stay a draft until you click **Save changes**, which saves all presets at once.

Each preset card has:

- **Model name**: what clients put in the `model` field, for example `coder`.
- **Description**: a note for people.
- **Aliases**: comma-separated extra names; `*` matches any text, so `claude-*-haiku-*` catches clients that ask for fixed model names.
- **Preset is active**: inactive presets show an **Off** badge.
- **Targets**: an ordered list tried top to bottom until one answers. Each target is a local model, a cluster model or `provider/model`; the input suggests every known id. Use the arrows to reorder, **×** to remove and **Add target** to extend the list.
- **Request settings**: optional **Thinking effort** (`none`, `minimal`, `low`, `medium`, `high`), **Temp**, **Top-p** and **Max tokens** applied to requests routed through this preset, with a switch between **Default if unset** and **Override client**.
- **Rules**: checked in order; the first rule that matches uses its target list (or keeps the preset's targets if left blank) and layers its own **Rule request settings** on top. **When** can be *the prompt is long* (with a token threshold, 32,000 by default), *the request uses tools*, *the request has images* or *reasoning effort* (any effort, or a specific level such as `none`, `low`, `medium`, `high`). Without rules, every request uses the targets and settings above.

## Providers

`/providers` connects cloud and other model APIs so their models can be used next to local ones. Everyone can see the list; only admins can change it. Details: [Providers and routing](providers-and-routing.md).

Each provider card shows its name, API type (**OpenAI-compatible**, **Anthropic Messages** or **Gemini**), its address, and badges for **Paused** and **No key**. The table lists the offered models as `provider/model`, with **Input / 1M** and **Output / 1M** token prices when known and the **Context** length. Clients call them by that full name, for example `openrouter/meta-llama/llama-4`.

Admins can:

- **Add provider**: choose a template (OpenAI, OpenRouter, Anthropic, Google Gemini, DeepSeek, Groq, Mistral, Together, **RunPod Serverless**, **RunPod GPU Pod**, **Vast.ai**, **Modal**, **Lambda Labs**, Ollama, or **Other (custom address)** with a selectable API type), adjust the **Name** (models appear as `name/model`) and **API address**, enter the **API key** (stored on the server and never shown again; optional for Ollama and custom addresses), then **Load models** and tick the models to offer.
- **Choose models**: reload the provider's model list and change the selection. Models that the provider no longer lists stay selectable.
- **Pause** / **Resume** a provider, remove single models with the bin icon, and **Remove provider**. Presets that used a removed provider fall back to their other targets.

Requests to providers are counted in [Statistics](#statistics), with cost when prices are known.

## Models

`/models` has five tabs: **Library · N**, **Discover** (operators and admins), **Convert** (operators and admins), **Auto-tune** (operators and admins) and **Downloads** (with the number of active downloads). The model library itself is explained in [Models](models.md).

### Library

The table lists every model Enif can serve from the models folder and the additional folders.

| Column | Shows |
|---|---|
| **Model** | Display name, id, and badges: **In memory**, **MoE *experts*×*active*** for mixture-of-experts models, **MLX** (Apple Silicon MLX directory), **ONNX**, **Vision** (the GGUF header says so, or a projector file was found for the model), **Text-to-speech**, **Speech-to-text**, **Image**, **Embedding**, **variant of *model*** |
| **Architecture**, **Params**, **Quant**, **Size** | From the model metadata and files |
| **Fit** | How the model fits with its current load preset: **Fits in VRAM**, **Partial offload**, **NVMe streaming**, **Too large** or **Unknown** |

Row actions:

- **Edit load preset** (slider icon) opens [Presets](#presets) with the preset studio set to this model.
- **Auto-tune** (gauge icon, on tunable chat LLM and Apple Silicon MLX rows) opens **Models → Auto-tune** pre-selected for this model.
- **Quantize** opens the **Convert** tab pre-filled with this local GGUF model.
- **Load** / **Unload** (operators).
- **Add a variant of this model** (admins, copy icon): a variant is the same file under its own name with its own load settings, for example a long-context or CPU-expert configuration. Enter the **Model name** clients will use (pre-filled with `<model-id>-variant`) and an optional **Display name**, then **Create variant**. The variant starts as a copy of the model's settings, and the preset studio opens for it.
- **Remove variant** (admins, bin icon on variants). The model file is kept.

Above the table: **Filter models**, **Import** (admins) and **Rescan** (operators). **Import** asks for the **Path to a .gguf file on the server**; turn on **Copy into the models folder** to copy it instead of using it where it is. **Rescan** re-reads all model folders, for example after you copied files in by hand.

### Discover

Search the Hugging Face Hub with **GGUF** | **Safetensors** | **MLX** pills, plus sort controls (**Trending**, **Downloads**, **Likes**, **Last modified**, **Newest**, **File size**) and ascending/descending direction. Hardware-aware **Recommendations** sit above the search list, highlighting hot repositories ranked by loadability, recent activity and popularity (zero-download repositories are excluded). Each repository row shows file size, last-modified date, downloads, likes, best estimated fit and a **Gated** badge for repositories that need an access token (set **Hugging Face token** under [Settings → Storage](#storage)).

For **Safetensors** repositories, click **Convert** to jump straight into the **Convert** tab with that repository pre-filled. For **MLX** repositories (such as `mlx-community/*`), click a row to download the complete MLX package directly into `models_dir`. For **GGUF** repositories, click a row to list its files: each quantization (file name, quant type, size, **N parts** for split files) and helper files such as **Vision projector** (`mmproj` files) or **MTP draft** (`mtp-*.gguf` and similar draft files for [speculative decoding](presets.md#speculative-decoding-mtp)). Importance-matrix and vocabulary files are left out.

Model files get a quick fit estimate against this server's GPU memory and total RAM: **Fits in VRAM**, **Partial offload** (fits in GPU memory plus RAM), and for files that do not fit in either, **NVMe streaming** when the name looks like a mixture-of-experts model (for example `-A3B`, `MoE`, `Mixtral`, `gpt-oss`) or **Too large** otherwise, because only MoE models can stream experts from disk. The estimate assumes the weights plus about 15 % for KV cache and compute buffers, so treat it as a first guide; the Library's **Fit** column uses the real preset. Projectors and drafts have no fit badge. **Download** starts the download and switches to the Downloads tab.

### Convert

Quantize local GGUF models (**Fit server**, **Standard**, **Smart MoE**, **Custom** tensor rules, optional `llama-imatrix`) or convert Hugging Face / server-local Safetensors checkpoints to **GGUF** or Apple Silicon **MLX** (with optional HF `revision` pinning). When cluster mode is active, a target picker runs the job on any online worker node via `?node=<worker>`. Shows a pre-flight plan (recommended quant, estimated output and scratch disk size, warnings), live progress bar, phase status, log tail and cancel button. Local folder inputs, calibration files and deleting source GGUFs require the **Admin** role.

### Downloads

Each download shows its status (**Queued**, **Downloading**, **Paused**, **Verifying**, **Completed**, **Cancelled**, **Failed**), a progress bar, the size downloaded and the current speed. Operators can pause, resume and cancel, and **Clear finished** removes completed, cancelled and failed entries. Downloads resume after interruptions, and finished models appear in the Library automatically.

## Hardware & Runtime

`/hardware` shows the machine and manages the llama.cpp runtime.

### Hardware

A summary line names the OS, the number of accelerators and the recommended backend. One card per GPU shows its index, whether it is integrated or discrete, the vendor, name, VRAM use with a meter and free space, a live **Load** meter, and the hardware details the driver reports (temperature, power draw and limit, fan speed, core and memory clocks, PCIe link generation and width, performance state, GPU core count, driver version, firmware/VBIOS version, CUDA compute capability and PCI bus address — unavailable fields are omitted), followed by the supported backends. The CPU card shows cores, threads and vendor, the CPU model, RAM use, a live **Load** meter, reported CPU and host details (clock speed, package temperature, L2/L3 cache, sockets and NUMA nodes, load average, swap, OS/kernel version and uptime), and detected SIMD instruction sets (`AVX2`, `FMA`, `F16C`, `AVX-512`, `VNNI`, `BF16`, `NEON`, `DotProd`, `I8MM`, `SME`).

### Inference runtime

Enif runs models with llama.cpp's `llama-server`. This card shows **Ready** or **Not installed**, and:

- **Accelerator backend**: **Auto**, **CUDA**, **VULKAN**, **ROCM**, **METAL** or **CPU**. *Auto* picks the recommended backend for this machine.
- **Release channel** (admins): **Official** (`ggml-org/llama.cpp`) or **Enif fork** (`rennerdo30/llama.cpp`, adds hot-expert pinning, expert profiling, and Linux CUDA builds).
- **Active binary**: backend, build, an **Enif fork** badge when running the fork (or any binary with `--moe-pin-mib`), and where it comes from (**Managed by Enif**, **Custom binary** set in Settings, or **From PATH**), with its path.
- **llama.cpp build** (admins): pin a build such as `b13171` or `enif-b1`, or leave it empty for the newest. A changed value is saved as the pin before installing, so later installs and the CLI use it too.
- **Install runtime** / **Update runtime** (admins) downloads and activates the build, with progress. A new build only becomes active after it starts successfully on this machine; otherwise the previous build stays and the error is shown.
- **Roll back** (admins, managed runtimes only) switches to the previously installed build. Loaded models keep running on the old binary until they are reloaded.

Without a runtime, models cannot load. [Installation](installation.md) covers backends, drivers and glibc requirements.

### Companion engines

Below the `llama.cpp` runtime card, **Companion engines** manages four runtimes in a 2×2 grid sharing the same GPU scheduler:

- **Speech-to-text (`whisper.cpp`)**: downloads `whisper-server` to serve `/v1/audio/transcriptions` and `/v1/audio/translations` for GGML Whisper `.bin` models in your models folder.
- **Image generation (`stable-diffusion.cpp`)**: downloads `sd-server` to serve `/v1/images/generations` and `/v1/images/edits` for `.safetensors`, `.ckpt`, and diffusion `.gguf` models (with automatic pairing of companion VAE, CLIP, T5, and LLM text encoders).
- **Managed ONNX Runtime**: downloads official CPU, NVIDIA CUDA or Apple Silicon CoreML shared libraries (plus **Silero neural VAD v6.3** for `/v1/realtime` voice calls) to serve **Kokoro-82M**, **tiny-voca** and **Parakeet-TDT 0.6B v2/v3**.
- **Apple Silicon MLX (`mlx-lm`)**: manages the Python environment used for native MLX serving (`mlx_lm.server`) and Safetensors → MLX conversion on macOS ARM64.

### Conversion & quantization tools

Displays discovered `llama-quantize` and `llama-imatrix` binaries alongside one-click install buttons for the `uv`-managed **Safetensors → GGUF** and **Safetensors → MLX** converters.

## Presets

`/presets` holds the load preset studio and auto-tune (legacy `/hardware?preset=<model-id>` bookmarks redirect here).

### Load preset studio

A load preset is the set of `llama-server` launch parameters for a model: how much goes on the GPU, the context length, cache types and so on. **Applies to** selects the **Default preset** (used by every model without its own) or a specific model. A model without its own preset shows *"This model uses the default preset. Saving creates its own preset."*

Operators can edit the fields and click **Save preset**. **Reset** discards unsaved edits on the default preset, or makes a model use the default preset again. Saved presets take effect the next time the model loads.

| Field | What it controls |
|---|---|
| **Residency** | **Keep loaded (pin)** keeps the model resident in VRAM (never evicted by LRU or idle TTL); **Load on startup** loads it automatically when Enif starts |
| **GPU offload** | **All layers** on the GPU, or a number of layers |
| **Context length** | Quick picks from 4K to 128K, or any value; warnings appear beyond the trained length |
| **Context warning** | **Warn above** a length, for models or builds known to degrade beyond it |
| **Flash attention** | Faster attention with less memory |
| **Batch / micro-batch** | Prompt-processing batch sizes; the micro-batch is the chunk the GPU processes at once |
| **Memory** | `mmap`, `mlock`, **Embeddings** mode, **Reranking** mode |
| **MoE offload** | Where mixture-of-experts weights go: **Auto**, **Off**, **All CPU** or **First N** layers' experts in system RAM (the layer count starts at 1) |
| **KV cache K / V** | Cache quantization: `f16`, `q8_0`, `q4_0` |
| **CPU threads** | **Auto** (physical cores) or a number |
| **Multi-GPU split** | **Layer**, **Row** or **Single**, plus optional tensor split proportions such as `1,1,2` |
| **Parallel slots** | **Auto** lets llama.cpp choose, or a fixed count; **Shared KV cache** lets slots share one cache |
| **Speculative decoding** | **MTP** multi-token prediction. **Automatic draft length** (on by default) leaves the draft length to llama.cpp and Enif's automatic limits; turn it off to set the number of **draft tokens** (starts at 3) |
| **Prompt cache** | **Reuse after edits (min tokens)** and the RAM for saved prompts (**Default RAM** or a value in MiB) |
| **Default sampling** | `temp`, `top-p`, `top-k`, `min-p`, `presence`, `repeat`; empty uses model defaults, requests can override |
| **MoE VRAM cache (MiB)** | **Auto** or an expert cache size on the GPU, plus **CPU miss share** (**Auto** or a percentage) |
| **MoE hot-expert pin (MiB)** | Permanently pin the busiest offloaded experts in GPU memory (Enif `llama.cpp` fork), optional **Warmup tokens** and **Record expert profile** |
| **MoE direct I/O** | **Auto**, **Force on**, **Force off** for streaming experts from NVMe |
| **Multi-pod & MLX** | `rpc_servers` for splitting a single `llama-server` model across private-network `enif rpc-worker` nodes; Apple Silicon MLX KV cache bits (`mlx_kv_bits`), Metal buffer cache limit (`mlx_cache_limit_mib`), and multi-Mac distributed (`mlx.launch` backend, pipeline/tensor strategy, hosts/hostfile); optional **Distributed VRAM pool (MiB)** (`distributed_vram_mib`) for heterogeneous pools; ONNX GPU offload toggle for Kokoro-82M and Parakeet-TDT |
| **Extra arguments** | Any other `llama-server` flags, for example `--seed 42` |

Every field is explained with guidance on when to change it in [Load presets](presets.md); mixture-of-experts options are covered in [MoE models](moe.md).

**VRAM budget bar.** For a model target, the bottom of the card shows the estimated memory split into **Weights**, **KV cache** and **Compute buffers**, the total against available VRAM (*"18.42 GiB needed · 24.00 GiB VRAM"*), the fit badge, and for MoE models the planned expert placement (for example *"MoE plan: first 12 layers' experts in RAM (9.10 GiB)"*). It updates as you edit, before you save.

### Auto-tune

Operators can let Enif find faster settings for the selected model. **Auto-tune** (next to **Applies to**) opens an explanation and **Start auto-tune**:

- Enif loads the model several times with different micro-batch sizes and, for mixture-of-experts models, different numbers of expert layers in system RAM and expert cache settings (when the best trial had no cache, it tries a real one: a tenth of the experts in RAM, at least 512 MiB). Each time it measures how fast a long prompt is processed and how fast a reply is generated.
- A run takes about 5 to 15 minutes. The server should be idle: the run stops as soon as other requests arrive, and the model is put back as it was.
- Your preset only changes when you apply a result.

While it runs, the panel below the preset fields shows *"Measuring: 4 of about 9 done"* and a **Stop** button. The results table lists **Micro-batch**, **Experts in RAM** and **Expert cache** (MoE models), **Prompts tok/s** and **Replies tok/s**, with the change against the **current preset** row. Badges mark **best overall**, **fastest replies** and **fastest prompts**. **Apply** saves that row as the model's preset; it takes effect the next time the model loads. Only one run can be active on a server. The same feature is available as `enif tune` ([CLI](cli.md)).

## Playground

**Run sample** sends one real request and can queue a model load. The sample uses one second of silence for speech recognition. Choose a model to transcribe audio, speak text (text-to-speech models play the result in the page), generate an image, inspect an embedding or rank documents. For chat models, `/playground` sends quick test messages through this server's `/v1/chat/completions` API, the same path your clients use. It is meant for checks, not as a chat app. Operators and admins only.

- **Model**: loaded models are listed first. The hint says *"Loaded and ready."* or *"Not loaded; the first message loads it."*
- **System prompt**, **Temperature** (0 to 2) and **Max tokens** under **Parameters**.
- Type a message; **Enter** sends, **Shift+Enter** adds a line. Replies stream in; **Stop** cancels. **Clear** empties the conversation.
- After each reply, the panel shows **First token** (ms) and **Speed** (tok/s) as measured in the browser.

The Playground uses your browser session, so it needs no API key. Playground requests appear in Live requests and Statistics under your account name.

## Settings

`/settings` (admins only) edits the server configuration. Nothing changes until you click **Save changes**. Every field maps to `config.toml`; see [Configuration](configuration.md) for the file format and [Security](security.md) for safe setups.

If you change the address, port or CORS setting, a note says *"Address or port changes take effect after the gateway restarts. Running requests are cut off."* with **Restart gateway**. After a port change the browser follows the server to the new address.

### Gateway

*Where the API and this web UI listen.*

- **Listen on**: **This machine** (`127.0.0.1`), **Network** (`0.0.0.0`, reachable from other machines) or **Custom**, with **Host** and **Port** fields.
- **Allow browser apps on other origins (CORS) to call /v1**: needed for browser-based clients served from another address.

### Model scheduling

![Model scheduling options including recovery, predictive loading and idle checks](images/settings.webp)

*Loading, queueing and unloading.* See [Scheduling](scheduling.md).

- **Load models on request**: a request naming a library model loads it automatically.
- **VRAM-aware scheduling**: only load a model next to others when its estimated VRAM fits; otherwise queue and swap.
- **Max loaded models**: upper limit, even when VRAM is free.
- **Unload when idle**: **Never** or 5, 30, 60 or 240 minutes.
- **Queue timeout** (seconds) and **Max queued requests**.

Three [automatic scheduling](scheduling.md#automatic-scheduling) options are enabled by default.

- **Restart failed engines** can restart a crashed process or retry an automatic load with CPU offload after a memory error. Clients handle any interrupted requests.
- **Preload frequently used models** uses recurring request intervals and spare capacity. Enable **Load models on request** for background loads.
- **Check inference while idle** runs a small local request outside user statistics. With loading on request enabled, Enif can temporarily start an otherwise idle engine.

### API access

*Who may call `/v1`.*

- **Require an API key for /v1**: also enforced automatically once an *Inference only* key exists.
- **Shared API key**: a single key from the config file. Prefer named keys under Users & API keys.

### Storage

*Models, runtimes and Hugging Face access.*

- **Models folder**, **Additional model folders** (comma-separated), **Runtime folder**.
- **Custom llama-server binary**: overrides the managed runtime when set.
- **Hugging Face token**: needed for gated repositories.

### Web access & security

*Addresses, proxies and sessions.*

- **Public URL**: the address users open, for example behind a reverse proxy. Required for single sign-on.
- **Session lifetime (hours)**.
- **Trusted proxy addresses** and **Trust X-Forwarded-For / -Proto from trusted proxies**: turn this on when Enif runs behind a reverse proxy so client addresses and HTTPS are detected.

### Sign-in methods

*How people sign in to this UI.* The server refuses to save when every method is off.

- **Local accounts**: username and password stored on this server.
- **Single sign-on (OpenID Connect)**: **Enable single sign-on**, **Button label**, **Issuer URL**, **Client ID**, **Client secret** (or `ENIF_OIDC_CLIENT_SECRET`), **Scopes**, **Groups claim**, **Allowed groups** (empty allows everyone), **Admin groups**, **Operator groups**, **Role for other users** and **Create accounts on first sign-in**. The **Redirect URI** to register at your identity provider is shown with a copy button.
- **Reverse proxy authentication**: **Trust identity headers from the proxy**, the **User header**, **Email header** and **Groups header**, group-to-role mapping and the default role. Headers are only honoured from the trusted proxy addresses.

### Secret fields

The shared API key, the Hugging Face token and the OIDC client secret are write-only. The field shows *"•••••••• (stored — type to replace)"* when a value is stored and *"Not set"* otherwise. Type a new value to replace it, or click **Clear** to remove it on save (*"Will be removed on save"*).

## Users & API keys

`/access` (admins only).

### Users

The table lists people who can sign in: name and email, a **You** badge for your own account, **Disabled** for disabled accounts, the **Role**, how they sign in (**Password**, **SSO** or **Proxy**) and the **Last sign-in**.

- Change a role with the role picker (not for your own account).
- **Set password** sets a new password (at least 8 characters) and signs the user out of all sessions.
- **Disable** / **Enable** and delete (bin icon) are available for everyone but yourself. Deleting a user also revokes their API keys.
- **Add user** asks for a username, an optional password (users who sign in through SSO or a proxy need none) and a role.

### API keys

Keys for apps, scripts and the `enif` CLI. Each entry shows the name, the scope, the start of the key, when and by whom it was created (*CLI* for keys made with `enif apikey create`) and when it expires. **Revoke** stops it immediately.

**Create key** asks for a **Name** (for example `open-webui`), a **Scope** and **Expires after (days)** (0 means never, at most 3650):

| Scope | Allows |
|---|---|
| **Inference only** | Only the OpenAI-compatible `/v1` API. Use this for apps such as Open WebUI. |
| **Viewer** | Read-only management API access; `/v1` is denied. |
| **Operator** | Management API as an operator (for example the `enif` CLI) plus `/v1`. Also what cluster workers need. |
| **Admin** | Full management API access plus `/v1`. Keep it secret. |

The secret is shown once, with a copy button: *"Copy the key now. It is not shown again."* A key never grants more than its creator currently has, so keys of a demoted or deleted user lose their rights.

## Your account

Click your name at the bottom of the sidebar to open **Your account**. You can change your password there: enter the **Current password** (if you have one), the **New password** (at least 8 characters) and **Confirm password**. Changing it signs out your other sessions. Accounts that sign in with single sign-on can set a password too, which also allows password sign-in. In local access mode (no accounts yet) this dialog is not available.

## Theme and text size

Two buttons on the right of the top bar adjust the display for your browser only; the settings are stored in the browser's local storage and do not affect other users.

- **Theme**: each click moves to the next choice: **follow the system** (monitor icon) → **dark** (moon icon) → **light** (sun icon) → back to following the system. Following the system is the default; the UI then uses your operating system's colour scheme and changes with it. Hover the icon to see the current choice.
- **Text size**: the *Aa* icon cycles through **smaller**, **default** and **larger** (90 %, 100 % and 115 %). This comes on top of automatic scaling: text and layout already grow with the window width, from 16 px on small windows to 19 px on large monitors. Hover the icon to see the current size.
