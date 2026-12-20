# Desktop app

The desktop app (`enif-gui`) runs Enif on the PC you are sitting at: it starts the local OpenAI-compatible server, loads models onto your GPU, and shows what is happening. This page covers what the app is for, its views, how it relates to `enif serve` and the web UI, where it keeps its files, and how it updates.

## What it is for

The desktop app is meant for local use on one machine. It covers the everyday tasks of hosting models for yourself:

- start and stop the local API server,
- find, download and load GGUF models,
- install the llama.cpp runtime and tune load presets,
- watch GPU memory, throughput and live requests,
- send a quick test prompt.

Statistics, routing presets, providers and clusters are available directly in the desktop app. The [web UI](web-ui.md) also offers filtered CSV exports, full server settings, users and API keys.

For a machine that should serve models around the clock, or a headless GPU server, use `enif serve` instead; see [Installation](installation.md) and [Operations](operations.md).

## Starting the app

| Platform | How to start |
|---|---|
| Windows (setup) | **Enif** in the Start menu. The setup installs to `%LOCALAPPDATA%\Programs\enif` without admin rights. |
| Windows (portable zip) | Run `enif-gui.exe` from the unpacked folder. |
| macOS, Linux | Run `enif-gui` from the unpacked `.tar.gz` archive. On Linux, `install.sh --gui` also installs it. |

`enif-gui --version` prints the version and exits.

When the app starts it:

1. reads the configuration and scans your model folders and hardware,
2. starts the local server on the configured address (by default `http://127.0.0.1:1234/v1`) unless `server.auto_start_server` is `false` in `config.toml`,
3. checks for updates in the background a few seconds later (see [Updating](#updating)).

If no llama.cpp runtime is installed yet, a banner at the top of every page except Hardware & Runtime says *"Install the inference runtime to start serving"* and names the GPU it detected and the recommended backend. **Install *BACKEND* runtime** downloads the official prebuilt `llama-server` for your OS and GPU; **Choose backend** opens Hardware & Runtime. If you click **Load** on a model before a runtime exists, the app installs the recommended runtime first and then loads the model automatically.

## Window layout

**Title bar.** The Enif emblem, a status capsule with **Serving**, **Stopped** or **Error**, the configured `host:port`, and a **Start server** / **Stop** button. On the right: live **VRAM** and **RAM** meters and the theme toggle. On Windows the app draws its own Windows 11 style title bar with the usual minimize, maximize (including Snap Layouts) and close buttons; on macOS and Linux it uses the system's window decorations.

**Navigation rail.** **Hosting**: Local Server, Models, Presets, Hardware & Runtime, Statistics, Routing, Providers and Cluster. **Utility**: Playground. Small badges show the number of ready models, active downloads (or the library size), custom per-model presets, and a **!** on Hardware & Runtime while no runtime is installed. Below 1180 px window width the rail collapses to icons.

The rail footer shows the runtime (backend and build, or *not installed*), your main GPU, the app version and a **Check updates** link.

**Toasts** in the bottom-right corner report results such as *"Loaded 'qwen3-30b-a3b' into VRAM"* or errors, and disappear after a few seconds.

**Theme.** The app starts in your system's light or dark theme. The sun or moon button switches for the current session; the choice is not saved.

## Views

### Local Server

The home view.

- **Key numbers**: **GPU memory** in use, **Models loaded** out of the slot limit, **Throughput** (average tokens per second of recent requests), **First token** (median latency in ms) and **Queue** (waiting requests and the oldest wait).
- **Models in memory**: a bar of planned VRAM per loaded model, then one row per model with its state (**Ready**, **Loading**, **Unloading**, **Finishing**, **Error**), chips for pinned residency, engine (`STT`, `IMAGE`), GPU layers, KV cache type, direct I/O and MTP limits (*MTP off*, *MTP ≤2*; see [Load presets](presets.md#speculative-decoding-mtp)), and buttons to unload it or edit its load preset. **Unload all** clears everything. A model picker at the bottom loads another model (**Load**, or **Install & load** while no runtime exists).
- **Connect**: the `/v1` endpoint with **Copy** (or **Start server** when it is stopped), two plain-language facts about access (*"Only this computer can connect"* or *"Reachable from your network"*, and whether an API key is required), and a client snippet for **curl**, **Python** or **TypeScript** with a copy button.
- **Live requests**: the latest `/v1` requests with time, status, endpoint, model, speed and tokens. Filter by model or endpoint, **Clear** the list, and select a request to see prefill and decode speed and previews of the prompt and response.

#### Server settings

**Server settings** in the Connect panel opens the network settings:

| Setting | Effect |
|---|---|
| **This computer** / **Network** | Listen on `127.0.0.1` (only this PC) or `0.0.0.0` (other machines on your network can connect) |
| **Port** | 1024 to 65535; default 1234 |
| **Load models on request** | A request that names a local model loads it automatically |
| **Allow browser apps (CORS)** | Lets browser-based clients from any origin call `/v1` |
| **Unload idle models after** | **Never**, **5 min**, **30 min** or **1 h** |
| **API key** | The shared API key for `/v1`; leave empty for open access. The eye button shows or hides it. |
| **Minimize to tray** | Windows only, opt-in (stored in `gui-prefs.json`); closing or minimizing hides Enif to the system tray until **Show Enif** or **Quit**. |

The toggles, the idle timeout and the API key are saved and take effect right away. Address and port changes apply when you click **Save and restart server**, which restarts the server; running requests are cut off. Before you choose **Network**, read [Security](security.md): anyone who can reach the port can use `/v1` unless a key is required.

The *"API key required"* fact in the Connect panel only reflects this shared key. Named API keys created in the web UI also protect `/v1` (see [Security](security.md)), even when the panel says *"No API key required"*.

### Models

- **Rescan** re-reads all model folders. **Add folder** picks an existing folder of `.gguf` files and adds it to the additional model folders. **Import GGUF** picks a single file and adds it to the library where it is (the file is not copied).
- **Library**: installed models (GGUF LLMs/embeddings/rerankers, Apple Silicon MLX directories, Whisper GGML `.bin`, ONNX speech/STT models, and Stable Diffusion `.safetensors`/`.ckpt`/`.gguf`) with name, size on disk and GPU fit (**Fits on GPU**, **Partial offload**, **NVMe stream**, **Too large**), badges for MoE layouts, `MLX`, `ONNX`, `STT`, `TTS`, `IMAGE`, `EMBED`, `RERANK`, `PINNED`, `VISION`, and `IN MEMORY`, **Auto-tune** shortcut for tunable chat/MLX models, **Quantize** shortcut for GGUFs, and **Load** / **Unload** (automatically installing the matching engine runtime if needed).
- **Discover**: search the Hugging Face Hub with **GGUF** / **Safetensors** / **MLX** pills, sort & direction controls (trending, downloads, likes, last modified, newest, file size), **Popular** chips, and hardware-aware **Recommendations** ranked by loadability, activity and popularity. Pick a GGUF or MLX repository to compare quantizations/fit and **Download**, or jump straight to **Convert** for Safetensors repositories. Gated repositories need a Hugging Face token (`hf_token` in `config.toml`, or the web UI's Settings).
- **Convert**: native subtab for **GGUF quantization** (`Fit server`, `Standard`, `Smart MoE`, `Custom` rules, `llama-imatrix`), **Safetensors → GGUF**, and **Safetensors → MLX** (Apple Silicon macOS), with optional cluster node target selector, HF `revision` pinning, pre-flight disk/fit plan, live progress bar and logs.
- **Auto-tune**: dedicated subtab to benchmark load settings for any tunable `llama.cpp` chat LLM (micro-batch, Flash Attention, KV cache quantization, MoE offload/cache/Direct I/O, MTP) or Apple Silicon MLX model (KV cache bits) and apply the fastest preset in one click.
- **Downloads**: the download queue with speed, progress, SHA-256 verification, **Pause**, **Resume**, **Cancel** and **Clear finished**. Finished models appear in the library on their own.

See [Models](models.md) for folders, multi-part files and vision projectors.

### Presets

- **Load preset studio**: pick **Global default preset** or a model under **Applies to** to edit engine-specific settings and save (with an **Auto-tune** shortcut button in the header for tunable models):
  - **llama.cpp models**: GPU offload, full-width context length selector up to **1M** (`1,048,576` tokens) with quick-pick chips (`4K`..`1M` + `Native`), logarithmic slider, and direct text entry (`200000`, `256k`, `1m`), context warning threshold, flash attention, batch sizes, memory options (`mmap`, `mlock`, `Embed`, `Rerank`), speculative decoding (MTP with auto draft length), prompt cache (`cache_reuse`, `prompt_cache_ram_mib`), default sampling (`temp`, `top-p`, `top-k`, `min-p`, `presence`, `repeat`), MoE offload, expert cache and hot-expert pinning, KV cache types, CPU threads, RoPE scaling, multi-GPU split, `RPC servers` (multi-pod VRAM splitting), optional `Distributed VRAM pool (MiB)`, parallel slots, direct I/O, **Residency** (`Keep loaded (pin)` and `Load on startup`), and the **Auto-tune** panel (shared live with the web UI).
  - **Apple Silicon MLX models**: **Residency**, MLX KV cache quantization bits (`2`/`3`/`4`/`6`/`8` or Auto, with an inline batching warning when quantized), KV group size, Metal buffer cache limit (`mlx_cache_limit_mib`, Auto uses MLX default), prompt cache size/bytes, LoRA adapter path, draft model path, `trust_remote_code`, extra args, and multi-Mac distributed settings (`mlx_distributed`: `ring`/`jaccl`/`jaccl-ring`/`mpi`, `pipeline` or `tensor` parallel, hosts/hostfile, optional `Distributed VRAM pool (MiB)`). Dead llama.cpp controls are hidden for MLX presets.
  - **ONNX models**: **Residency**, CPU threads, and GPU offload toggle for GPU-capable families (**Kokoro-82M**, **Parakeet-TDT**).
  - **whisper.cpp models**: Residency (`Keep loaded (pin)`, `Load on startup`), GPU acceleration, flash attention, default language, CPU threads, and extra CLI arguments.
  - **stable-diffusion.cpp models**: Residency, CPU offload for text encoders, VAE tiling, diffusion flash attention, default steps, default CFG scale, CPU threads, extra CLI arguments, and paired companion components (`VAE`, `CLIP-L`, `CLIP-G`, `T5-XXL`, `LLM`).
- A live **VRAM budget** bar shows how weights, KV cache (for LLMs) and compute buffers fit your GPU. [Load presets](presets.md) explains each setting.

### Hardware & Runtime

- One card per GPU (integrated, discrete or unified memory) and one for the CPU, with live memory use and hover hardware telemetry (clocks, temperature, L2/L3 cache, PCIe link, driver/firmware, SIMD instruction sets).
- **Inference runtime**: the **Accelerator backend** (**Auto**, **CUDA**, **Vulkan**, **ROCm**, **Metal**, **CPU**), **Release channel** (**Official** or **Enif fork**), the active binary, **Runtime build pin** (`runtime_build`) input, **Install** or **Update *BACKEND* runtime**, **Roll back** (when a previous build exists), and **Use custom binary…** to point Enif at your own `llama-server`.
- **Companion engines**: one-click **Install** / **Update**, **Roll back**, and **Custom binary…** controls for **Speech-to-text (`whisper.cpp`)**, **Image generation (`stable-diffusion.cpp`)**, **Managed ONNX Runtime** (CPU, CUDA or CoreML + Silero neural VAD v6.3), and **Apple Silicon MLX** (`mlx-lm` environment on macOS ARM64), sharing the same GPU scheduler and backend preference.
- **Conversion & quantization tools**: shows discovered `llama-quantize` and `llama-imatrix` paths and one-click installs for the `uv`-managed **Safetensors → GGUF** and **Safetensors → MLX** converters.

### Statistics, Routing, Providers and Cluster

**Statistics** shows GPU allocation, measured and planned memory, placement reasons and the last inference check. Toggle recovery, predictions and idle checks here. **Cluster** includes worker import permission and per-worker [automatic model copies](cluster.md#automatic-model-copies).

- **Statistics** shows request totals, latency, costs, model and client breakdowns and the scheduler history. Pick a time period or refresh manually.
- **Routing** lets you edit aliases, ordered targets, overrides and conditions. **Test route** previews the draft using a model name and optional JSON body. The simulator makes no inference request. Save to activate the rules.
- **Providers** manages external endpoints, protocol, credentials, model IDs and prices.
- **Cluster** manages workers, local serving, **Allow worker self-registration** (`POST /api/cluster/register`), node **Tools** capability chips (installed converter tools), and live health. Save changes to apply them. Reload discards edits in the current section.

In **Presets**, enable **Always ready** on a speech model and save. Enif queues it immediately and pins it across automatic swaps. Leave the language models unpinned for on-demand use.

![Desktop routing with a draft simulator and ordered targets](images/desktop-routing.webp)

![Desktop statistics with model, client, route and endpoint breakdowns](images/desktop-statistics.webp)

### Playground

Choose **Run sample** to send one real request to the selected model. It can load a model or trigger a swap. The sample uses a second of silence for speech recognition. You can also transcribe a file, speak text and save the WAV, generate and save a PNG, inspect embeddings or rank a list of documents.

A quick check that a model answers: choose the **Target model**, set **Temperature**, **Max tokens** and an optional **System prompt**, type a prompt and press Enter. The reply streams in, and **Last run** shows first-token latency and tokens per second. Requests go through the same `/v1/chat/completions` endpoint your clients use, so the server must be running.

The Playground sends the shared API key from Server settings when one is set. Otherwise, against the local loopback server, it authenticates automatically with `local-admin.token` so it works even when named `inference` API keys protect `/v1`. (The token is never sent to non-loopback addresses.)

## Using the web UI next to the app

The desktop app runs the full Enif server, including the web UI (unless `web.enabled = false`). While the app is running, open `http://127.0.0.1:1234/` (or your configured port) in a browser to access additional management tools such as settings, accounts, API keys and usage exports.

Until the first account exists, a browser on the same PC has full admin access without signing in. If you switch the server to **Network**, other machines can reach the web UI too, but they cannot manage anything until you create an admin account. See [Web UI](web-ui.md#signing-in-and-first-run-setup).

Settings changed elsewhere while the app is open (in the web UI, through the management API, or by applying an auto-tune result) are picked up by the window right away, so a later change in the window saves on top of them instead of writing an older copy back. Editing `config.toml` by hand while the app runs is different: the app does not reread the file, and its next save overwrites your edits, so close the app before you edit the file.

## How the app relates to `enif serve`

The desktop app and `enif serve` are two front ends for the same server code. Both:

- read and write the same configuration file and data directory (see [Where settings and data live](#where-settings-and-data-live)),
- use the same accounts and API keys,
- listen on the configured address, `127.0.0.1:1234` by default.

Because they share the port, run only one of them at a time with the same configuration. If `enif serve` (for example as a service) already holds the port, the desktop app's status shows **Error** with a message such as *"Failed to bind 127.0.0.1:1234"*. Either stop the other instance, or give one of them a different port (`enif serve --port 1235`, or **Server settings → Port** in the app).

The `enif` CLI works against whichever one is running: `enif ps`, `enif load`, `enif unload` and `enif tune` talk to the server on the configured address. See [CLI](cli.md).

## Minimizing, closing and running in the background

- **Minimize** sends the window to the taskbar or dock. The server and loaded models keep running.
- **Close** quits Enif: the server stops and the model processes it started are shut down. On Windows and Linux, model processes are also tied to the app's process, so they end even if the app crashes or is killed.
- The app supports an opt-in **Minimize to tray** toggle in Server settings on Windows (stored in `gui-prefs.json`); closing or minimizing hides it to the notification area with **Show Enif** and **Quit**. There is no "run at login" option in the GUI (use `enif service install --user` instead).

If you want models available without the window open, run the headless server instead. On Linux, `enif service install` sets up a systemd service; on macOS it adds a launchd agent that starts Enif when you log in. See [Operations](operations.md).

## Where settings and data live

Settings are stored in `config.toml`; everything else is in the data directory. Both are per user:

| Platform | Configuration file | Data directory |
|---|---|---|
| Windows | `%APPDATA%\rennerdo30\enif\config\config.toml` | `%LOCALAPPDATA%\rennerdo30\enif\data\` |
| macOS | `~/Library/Application Support/dev.rennerdo30.enif/config.toml` | `~/Library/Application Support/dev.rennerdo30.enif/` |
| Linux | `~/.config/enif/config.toml` (or `$XDG_CONFIG_HOME/enif/`) | `~/.local/share/enif/` (or `$XDG_DATA_HOME/enif/`) |

If the `ENIF_HOME` environment variable is set, both the configuration file and the data live in that one directory instead.

The data directory holds:

| Path | Contents |
|---|---|
| `models/` | Default models folder (downloads go here) |
| `runtime/` | Managed llama.cpp builds |
| `auth.json` | Accounts, sessions and API keys |
| `local-admin.token` | Token the `enif` CLI uses for admin commands on the same machine |
| `usage/` | Usage statistics, one file per day |
| `vram-learned.json` | GPU memory measured on earlier loads, used for planning |
| `update-check` | Time of the last update check |

The models and runtime folders can be moved in `config.toml` (`models_dir`, `extra_model_dirs`, `runtime_dir`); see [Configuration](configuration.md). Uninstalling Enif on Windows removes the program files only; your models, settings and accounts stay.

## Logs

The desktop app writes its log to the console only (no log file). On macOS and Linux, start `enif-gui` from a terminal to see it; set `RUST_LOG` to change the detail, for example `RUST_LOG=enif=debug enif-gui`. The default is `enif=info,warn`. For file logs, use `enif serve`, which writes daily log files to `<data directory>/logs`.

## Updating

The app checks GitHub Releases for a newer version once a day, a few seconds after it starts. **Check updates** in the rail footer checks immediately and reports the result, for example *"Enif 0.1.0 is up to date (stable channel)"*.

When an update is found, a banner says *"Enif *version* is available"*:

- **Installed Windows copies** (from the setup) offer **Install & restart**. The app downloads the new setup and `SHA256SUMS.txt`, refuses to continue unless the checksum matches, then runs the setup silently. The setup waits up to 30 seconds for Enif to close, replaces the program files and starts Enif again. Settings, models and accounts are not touched.
- **Portable Windows copies, macOS and Linux** offer **Open release**, which opens the release page so you can download the new archive yourself. On Linux installs made with `install.sh`, run `install.sh update` instead.

The dismiss button hides the banner until the next check.

**Channels.** A beta build (for example `0.1.0-beta.4`) follows the beta channel and is offered the newest release, beta or stable. A stable build only sees stable releases. Two environment variables change this:

| Variable | Effect |
|---|---|
| `ENIF_UPDATE_CHANNEL=stable` or `beta` | Follow that channel regardless of the installed version |
| `ENIF_NO_UPDATE` (any value) | Turn update checks off; **Check updates** then says updates are disabled |

The updater only contacts fixed GitHub URLs of the Enif repository and only downloads over HTTPS.
