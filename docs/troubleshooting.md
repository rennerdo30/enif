# Troubleshooting

Symptoms, likely causes and fixes, grouped by area. When something is not covered here, the server log usually says what went wrong: run `enif serve` in a terminal, or see [Logs](operations.md#logging) for where the service writes them. `RUST_LOG=debug` shows much more.

## First checks

```bash
enif hw                # GPUs, VRAM, recommended backend
enif runtime status    # which llama-server Enif uses
enif health            # does the server answer? (exit code 0 = yes)
enif ps                # what is loaded on the server
```

The **Live requests** table on the Local Server page shows every request with its status, queue time and error. A model's recent `llama-server` output is kept with its slot and shown when a load fails.

## Installation and runtime

**"Install the inference runtime to start serving" / no runtime found.**
Enif needs a llama.cpp build. Install one from **Hardware & Runtime**, the desktop banner, or `enif runtime install`. On servers installed with `install.sh --system` the runtime belongs to the `enif` user; install it as that user (`sudo -u enif ENIF_HOME=/var/lib/enif /opt/enif/enif runtime install`), not as root. See [The llama.cpp runtime](installation.md#the-llamacpp-runtime).

**A runtime update fails with a message about a newer C library.**
The new llama.cpp build needs a newer glibc than your distribution has. Enif keeps the previous build active. Use the Docker image, pin an older build, or build llama.cpp yourself. See [glibc and older distributions](installation.md#glibc-and-older-distributions).

**A new llama.cpp build behaves worse.**
Roll back with **Roll back** on Hardware & Runtime or `enif runtime rollback`, then pin a known-good build (`runtime_build` in `config.toml` or the build field in the web UI). See [Pinning a build](installation.md#pinning-a-build).

**The wrong backend is used (for example Vulkan instead of CUDA).**
`enif hw` shows what Enif detected. Pick the backend explicitly on Hardware & Runtime and install that runtime. On NVIDIA, make sure the driver is installed and `nvidia-smi` works.

**macOS refuses to open the downloaded binaries.**
The release binaries are not notarized. Remove the quarantine flag: `xattr -d com.apple.quarantine enif enif-gui`.

**Accounts or keys created with `enif user` or `enif apikey` do not show up on the server.**
The CLI edits the `auth.json` of the data folder it resolves for the user who runs it. Without `ENIF_HOME`, root on a system install edits root's own data folder, not the service's. Pass the service's folder: `sudo ENIF_HOME=/var/lib/enif /opt/enif/enif user list`, or run as the service user (`sudo -u enif ENIF_HOME=/var/lib/enif /opt/enif/enif user list`). Running these commands as root no longer breaks the service: a rewritten `auth.json` keeps the owner of the previous file.

**`enif serve` cannot read `auth.json` or `config.toml` after a restore or a manual copy.**
Files you copy into the data folder as root are owned by root with mode `0600`, so the service user cannot read them. Give them back: `sudo chown enif:enif /var/lib/enif/config.toml /var/lib/enif/auth.json`.

**Settings were reset to defaults.**
If `config.toml` has a syntax or type error, Enif logs `Failed to read config at …; using defaults`, copies the broken file to `config.invalid-YYYYMMDD-HHMMSS.toml` (UTC time) next to it, and starts with defaults. Saving settings later writes the defaults over `config.toml`, but the copy keeps your old settings: fix the error in the copy and put it back as `config.toml` while Enif is stopped. Keep a backup of `config.toml` anyway; see [Backups](operations.md#backups).

## Loading models

**A model fails to load right away.**
The error shows the last `llama-server` lines. Common causes:

- *Out of memory* (`cudaMalloc failed`, `ErrorOutOfDeviceMemory`): the preset needs more GPU memory than is free. Lower the context length, use a `q8_0` KV cache, reduce GPU layers, or for MoE models move experts to system RAM. Other programs (browsers, games) also use GPU memory; the GPU memory view on the Local Server page shows how much.
- *Unknown argument*: an option in **Extra arguments** that this llama.cpp build does not know, or an MoE cache option that needs a build with that feature. Remove it or update the runtime.
- *Unsupported architecture*: the model is newer than your llama.cpp build. Update the runtime.

**Enif says a model does not fit, but it should.**
The plan includes the KV cache for the full context length, the compute buffers, the vision projector and any MTP draft. The budget bar in the preset studio shows the parts. Lower the context or quantize the KV cache. After a model has run once, Enif plans with its measured size. See [GPU memory planning](presets.md#gpu-memory-planning).

**A vision model loads with the wrong projector, or without one.**
Enif looks for `mmproj*.gguf` next to the model first, then at most one folder up (a repository folder that keeps quantizations in subfolders), but never in the models folder itself unless the model file lies there too. Keep each model in its own folder with its own projector, or put the projector in the repository folder directly above the quantization folders. See [Models](models.md).

**`404 model_not_found` for a model that exists.**
A partial name only matches when exactly one model contains it. Use the full id from **Models** or `enif ls`, or a longer part of it. Routing presets and provider models are matched by their exact names.

## Requests and speed

**Clients suddenly get `401` or `403`.**
`/v1` became protected: an admin turned on **Require an API key for /v1**, set a shared key, or created the first *Inference only* key. While `/v1` is open, every request is served, even with a placeholder key; once it is protected, an unknown key gets `401` and a viewer key `403`. Give each client its own *Inference only* key. See [Protecting /v1](security.md#protecting-v1).

**Clients get `429` or `503`.**
`429` means the queue is full; `503` means a request waited longer than the queue timeout, usually while a large model loaded or another model finished its requests before a swap. Both carry `Retry-After: 5`, so clients that retry wait a moment and try again. Raise **Max queued requests** or **Queue timeout** in Settings, allow more loaded models, or add GPU capacity. See [Scheduling](scheduling.md#what-clients-see).

**Every follow-up turn is as slow as the first one.**
The prompt cache only helps when the start of the prompt stays identical. The Statistics page marks clients whose cache hit rate stays below 10%. For Claude Code, set `CLAUDE_CODE_ATTRIBUTION_HEADER=0`; other clients may put timestamps or changing IDs at the start of the system prompt. See [Connecting clients](clients.md).

**Generation is much slower than expected.**
Check that the model is fully on the GPU (the slot shows *all layers on GPU*; *MoE offload* means some experts run from system RAM). Run **Auto-tune** to compare micro-batch sizes and expert placements. On multi-GPU servers, an uneven split shows in the per-GPU meters. See [Large MoE models](moe.md) and [Auto-tune](presets.md#auto-tune).

**Long prompts are slow to start.**
Prompt processing (prefill) scales with the micro-batch size. Try `-ub` 2048 or 4096, or let auto-tune measure it. MoE models with experts in RAM benefit most.

**Answers stop early or lose track in long conversations.**
The conversation is longer than the context length of the preset. Raise it (it costs GPU memory), or let the client trim history. A context warning in the preset studio flags lengths beyond what the model was trained on.

## Web UI and desktop app

**The browser shows a "web UI not built" page.**
You built Enif from source without building the web UI first. Run `npm ci && npm run build` in `web/`, then rebuild. See [Development](development.md).

**Live updates in the web UI stop behind a reverse proxy.**
The UI uses server-sent events on `/api/events`. Turn off response buffering for that path. See the proxy examples in [Security](security.md).

**The taskbar still shows the old icon after an update (Windows).**
Windows caches icons. The installer asks Explorer to refresh them; if the old icon stays, unpin and pin Enif again, or sign out and back in.

## Cluster

**A worker shows *Offline*.**
The master cannot reach the worker's address. Check the URL (including the port), firewalls, and that the worker runs. Health checks run every 3 seconds.

**A worker shows *Unauthorized*.**
The worker rejected the API key. Create a key with the *operator* scope on the worker and enter it on the master. See [Cluster](cluster.md).

**Requests always go to the same node.**
Follow-up turns of a conversation stay on the node that holds its prompt cache unless that node is much busier. New conversations spread by load. See [Conversation affinity](cluster.md).

## Getting more information

- Raise logging: `RUST_LOG=enif=debug,enif_server=debug,enif_runtime=debug enif serve`.
- `llama-server` runs with `--metrics`; its Prometheus metrics are available on its local port while a model is loaded.
- When you report a problem, include the Enif version (`enif --version`), the llama.cpp build (`enif runtime status`), `enif hw` output, the model id and preset, and the log lines around the error.
