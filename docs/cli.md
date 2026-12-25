# Command-line reference

This page documents every `enif` command, flag and environment variable. Use it when you run Enif headless, script it, or manage a server over SSH. For a guided first run see [Getting started](getting-started.md); for the settings file the commands read, see [Configuration](configuration.md).

The same `enif` binary is the server (`enif serve`) and the client for it. Some commands talk to a running server over HTTP; the rest work directly on the files of this machine.

## Commands at a glance

| Command | What it does | Needs a running server | Minimum access |
|---|---|---|---|
| [`serve`](#enif-serve) | Runs the API server and web UI in the foreground | No (it *is* the server) | - |
| [`ls`](#enif-ls) | Lists local GGUF models with an estimated fit | No | - |
| [`ps`](#enif-ps) | Shows loaded models | Yes | Viewer |
| [`load`](#enif-load) | Loads a model, optionally with changed settings | Yes | Operator |
| [`unload`](#enif-unload) | Unloads one model or all of them | Yes | Operator |
| [`tune`](#enif-tune) | Measures load settings and saves the fastest | Yes | Viewer for `--status`, else Operator |
| [`quantize`](#enif-quantize) | Quantizes a local GGUF model on the server | Yes | Operator (Admin for `--calibration-file` or `--delete-source`) |
| [`convert`](#enif-convert) | Converts Safetensors checkpoints to GGUF or MLX and manages converter tools | Yes | Viewer for `status`/`tools`, Operator for jobs, Admin for `install`/`--local`/`--calibration-file` |
| [`search`](#enif-search) | Searches Hugging Face for GGUF repositories | No | - |
| [`pull`](#enif-pull) | Downloads a GGUF model from Hugging Face | No (tells a running server to rescan) | Operator for the rescan |
| [`hw`](#enif-hw) | Shows CPUs, RAM, GPUs and the recommended backend | No | - |
| [`health`](#enif-health) | Exits 0 when the server answers | Yes | None |
| [`rpc-worker`](#enif-rpc-worker) | Runs a `llama.cpp` RPC worker to share GPU VRAM with a primary server | No | - |
| [`runtime`](#enif-runtime) | Shows, installs or rolls back llama.cpp | No | - |
| [`user`](#enif-user) | Manages accounts | No (a running server picks up changes) | File access |
| [`apikey`](#enif-apikey) | Manages API keys | No (a running server picks up changes) | File access |
| [`service`](#enif-service) | Installs Enif as a systemd or launchd service | No | root for a system service |

"File access" means you run the command as the operating system user that owns Enif's data directory (see [Data directory and ENIF_HOME](#data-directory-and-enif_home)).

Run `enif --help` or `enif <command> --help` for the built-in summary, and `enif --version` for the version.

## Global options

These options are accepted by every command, before or after the command name. Only the commands that talk to a server use them: `ps`, `load`, `unload`, `tune`, `health` and the rescan at the end of `pull`. The other commands ignore them.

| Option | Environment variable | Default | Meaning |
|---|---|---|---|
| `--server-url <URL>` | `ENIF_SERVER_URL` | `http://<server.host>:<server.port>` from `config.toml` (`127.0.0.1` when the host is `0.0.0.0`), so `http://127.0.0.1:1234` without a config file | Base URL of the Enif server, without `/v1`. A trailing `/` is removed. |
| `--api-key <KEY>` | `ENIF_API_KEY` | none, then the local admin token (see below) | API key sent as `Authorization: Bearer <KEY>`. Help output never shows the value of `ENIF_API_KEY`. |

A command-line flag wins over its environment variable.

`enif serve` has its own `--api-key` flag with a different meaning (the shared inference key, see [`enif serve`](#enif-serve)). In `enif serve --api-key …`, the flag belongs to `serve`.

```bash
# Control a remote server for one command
enif --server-url http://gpu-server-1:1234 --api-key enif_3f9c... ps

# Or set it for the whole shell session
export ENIF_SERVER_URL=http://gpu-server-1:1234
export ENIF_API_KEY=enif_3f9c...
enif ps
enif unload --all
```

## How the CLI reaches and authenticates to a server

### Which server

The CLI reads `config.toml` of the current user (or of `ENIF_HOME`) and builds the default URL from `[server] host` and `port`. If you started the server with different values on the command line, for example `enif serve --port 8080`, the config file does not know that, so pass `--server-url http://127.0.0.1:8080` to the control commands.

### Which credentials

For each control command the CLI picks credentials in this order:

1. `--api-key`, or `ENIF_API_KEY`.
2. The **local admin token**, if the server URL points at this machine (`localhost`, `127.0.0.1`, `::1` or another loopback address). Every `enif serve` writes a fresh random token to `local-admin.token` in its data directory at startup, readable only by the server's user on Linux and macOS. The CLI reads that file and sends it as a bearer token. The server accepts it only from loopback connections and treats it as an admin.
3. Nothing. That works only while the server has no accounts yet: before the first account exists, direct loopback clients get admin access.

So on the server itself, as the user that runs it and with the same `ENIF_HOME`, `enif ps`, `enif load` and `enif tune` work without creating a key. From any other machine you need an API key with enough scope:

| Command | Key scope needed |
|---|---|
| `ps`, `tune --status` | `viewer` or higher |
| `load`, `unload`, `tune` (run, `--stop`, `--apply`), `pull` rescan | `operator` or higher |

An `inference` key is not enough for any control command. The `enif` CLI does not sign in with a username and password; it always uses a key or the local token. A key created in the web UI by a user never grants more than that user's current role.

```bash
# On the server: create a key for remote control (printed once)
enif apikey create laptop-cli --scope operator

# On your laptop
enif --server-url http://gpu-server-1:1234 --api-key enif_... load qwen3-30b-a3b
```

The local token does not help in two cases:

- The server listens on a specific non-loopback address only (for example `host = "192.168.1.20"`). The CLI then connects to that address, which is not a loopback connection. Use an API key, or listen on `0.0.0.0` so `127.0.0.1` also works.
- You run the CLI as a different OS user or with a different `ENIF_HOME` than the server, so it cannot read the token file. On a system install, run commands as the service user: `sudo -u enif ENIF_HOME=/var/lib/enif enif ps`.

When a server answers `401` or `403`, the error message ends with a hint to pass `--api-key` or set `ENIF_API_KEY`.

The shared key from `[server] api_key` (or `enif serve --api-key`) also works as `--api-key`. It has operator rights. Named keys are easier to revoke; see [Security](security.md).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success. Also for `enif tune` when a run was stopped (by you or because other requests arrived). |
| `1` | The command failed: server unreachable, HTTP error, not found, permission denied, a failed auto-tune run, or a failing service manager. The reason is printed to stderr as `error: …`. |
| `2` | Invalid command line: unknown flag, bad value, missing argument or conflicting flags. Printed by the argument parser together with usage help. |

`enif health` is built for scripts: it exits `0` only when `/health` answers with a 2xx status within 4 seconds.

## enif serve

Runs the OpenAI- and Anthropic-compatible API (`/v1`), the control routes the CLI uses, the management API (`/api`) and the web UI in the foreground until you press Ctrl+C (or the process gets SIGTERM on Linux and macOS). On shutdown it stops the HTTP server, unloads every model and saves usage statistics.

```text
enif serve [--host <HOST>] [--port <PORT>] [--cors <true|false>] [--api-key <KEY>]
           [--jit <true|false>] [--idle-ttl <SECONDS>] [--model <MODEL>]
```

| Flag | Overrides | Default (from `config.toml`, else built-in) | Meaning |
|---|---|---|---|
| `--host <HOST>` | `server.host` | `127.0.0.1` | Address to listen on. `0.0.0.0` listens on all IPv4 interfaces (your network). |
| `--port <PORT>` | `server.port` | `1234` | TCP port for everything: `/v1`, `/api`, the web UI and `/health`. |
| `--cors <true\|false>` | `server.cors_enabled` | `true` | Adds permissive CORS headers to the `/v1` routes so browser apps from other origins can call them. The value is required. |
| `--api-key <KEY>` | `server.api_key` | none | Shared API key. While it is set, `/v1` requires a key, and this key also works for control commands with operator rights. Prefer named keys from `enif apikey create`. |
| `--jit <true\|false>` | `server.jit_load` | `true` | Load a model automatically when a request names it. With `false`, requests only reach models that are already loaded. |
| `--idle-ttl <SECONDS>` | `server.idle_ttl_secs` | `1800` | Unload a model after it has been idle this long. `0` never unloads. |
| `--model <MODEL>` | - | none | Load this model at startup with its saved preset. Matched like the `model` field of a `/v1` request: the exact id, the id or display name ignoring case, or a part of the id that matches exactly one model (see [Models](models.md#model-ids)). Prints a warning and keeps running if nothing matches, several models match, or the load fails. |

The flags `--host`, `--port`, `--cors`, `--api-key`, `--jit` and `--idle-ttl` apply to this run only and are never written to `config.toml`. If an admin saves settings in the web UI while the server runs, a field that still holds its flag value is saved with the value from the file; a field someone changed after the start is saved as changed.

At startup `serve` prints the hardware, the llama.cpp runtime it found, the number of local models and the URLs:

```text
Enif Local Model Server 0.1.0-beta.4
  Hardware : NVIDIA GeForce RTX 4090 | VRAM 23.99 GiB | RAM 63.85 GiB
  Runtime  : /home/ai/.local/share/enif/runtime/cuda/b13171/llama-server (Cuda)
  Library  : 7 local GGUF model(s) in /home/ai/.local/share/enif/models
  API      : http://0.0.0.0:1234/v1
  Web UI   : http://0.0.0.0:1234/
Press Ctrl+C to stop the server and release VRAM.
```

While no account exists it also prints a **one-time setup token** for creating the first admin from another machine (and writes it to the log). See [Security](security.md).

It refuses to start if the account store (`auth.json`) exists but cannot be read, so that accounts on disk are never overwritten. Fix or move the file, then start again.

`serve` logs every request (method, path, status, model, duration, queue time, time to first token, tokens per second) and writes daily log files to `<data dir>/logs`, keeping 14 days. See [Logging](#logging).

Examples:

```bash
# Local use on this machine only (defaults)
enif serve

# Team server on the network, preloading a model
enif serve --host 0.0.0.0 --port 1234 --model qwen3-30b-a3b

# Keep models loaded until you unload them, and only serve loaded models
enif serve --idle-ttl 0 --jit false
```

To run the server in the background, use [`enif service`](#enif-service), Docker, or your own service manager. See [Installation](installation.md) and [Operations](operations.md).

## enif ls

Scans the model folders on this machine and prints one line per model. It does not contact the server.

```text
enif ls [--dir <PATH>]
```

| Flag | Default | Meaning |
|---|---|---|
| `--dir <PATH>` | none | Also scan this folder (in addition to `models_dir` and `extra_model_dirs`). |

Columns: model id, quantization, parameter count, file size (all parts of a split model) and the estimated fit for this machine's GPUs and RAM with the model's saved preset (`Full GPU`, `Partial Offload`, `NVMe Stream`, `Too Large` or `Unknown`). See [Models](models.md) for how ids are formed and [Concepts](concepts.md) for what the fit means.

Variants (see [Models](models.md)) are not listed here; `enif ls` shows model files only.

```bash
enif ls
enif ls --dir /mnt/nvme/gguf
```

## enif ps

Shows the models loaded on the server, from `GET /enif/status`.

```text
enif ps
```

The header shows the server address and the number of loaded models. Each row shows the model id, the backend, the estimated VRAM, how many requests the model served, and a summary of its load preset (GPU layers, context, flash attention, KV cache type, and the expert offload plan for MoE models).

```text
Enif Server http://0.0.0.0:1234/v1 (1 slot(s) loaded)
MODEL ID                                 BACKEND  VRAM EST   REQS     PRESET
------------------------------------------------------------------------------------------------
qwen3-30b-a3b-Q4_K_M                     cuda     19.84 GiB  42       GPU: All · ctx 32768 · FA · KV:q8_0
```

## enif load

Loads a model on the server (`POST /enif/models/load`), waits until it is ready and prints the port, backend and preset.

```text
enif load <MODEL> [--gpu-layers <N>] [--ctx <TOKENS>] [--kv-quant <f16|q8-0|q4-0>]
          [--no-flash-attention] [--moe-offload <auto|off|all-cpu|first-n>]
          [--moe-cpu-layers <N>] [--moe-cache-mib <MIB>] [--moe-cache-cpu-share <0.0-1.0>]
          [--moe-direct-io <auto|on|off>] [--moe-pin-mib <MIB>]
          [--moe-pin-warmup <N>] [--moe-expert-stats]
```

The CLI sends only the flags you give (as `overrides`, see [`POST /enif/models/load`](api.md#post-enifmodelsload)). The server applies them on top of the model's preset saved **on the server**, so settings you do not pass keep the server's saved values, also against a remote server. The changes apply to this load only; they are not saved. Use the web UI's preset studio or [`enif tune --apply`](#enif-tune) to save settings.

| Flag | Preset field | Default | Meaning |
|---|---|---|---|
| `<MODEL>` | - | required | Model id. The server also accepts the display name or a part of the id that matches exactly one model, and uses that model's saved preset. |
| `--gpu-layers <N>` | `gpu_layers` | saved preset | Number of layers on the GPU (`-ngl`). `0` runs on the CPU only. |
| `--ctx <TOKENS>` | `context_length` | saved preset | Context length (`-c`). |
| `--kv-quant <f16\|q8-0\|q4-0>` | `kv_cache_k`, `kv_cache_v` | saved preset | KV cache type for both keys and values. `q8_0` and `q4_0` (the `config.toml` spelling) are accepted too. |
| `--no-flash-attention` | `flash_attention` | saved preset | Turns flash attention off. |
| `--moe-offload <auto\|off\|all-cpu\|first-n>` | `moe_offload` | saved preset | Where MoE expert weights live. `all-cpu` keeps all of them in system RAM (`-cmoe`), `first-n` the first N layers (`-ncmoe`). The `config.toml` spellings `all_cpu` and `first_n_layers` (and `first_n`) are accepted too. |
| `--moe-cpu-layers <N>` | `moe_cpu_layers` | saved preset | Number of layers whose experts stay in RAM with `first-n`. |
| `--moe-cache-mib <MIB>` | `moe_cache_mib` | saved preset | GPU memory for caching experts that live in RAM. `0` turns the cache off. Only used while experts are offloaded to RAM. |
| `--moe-cache-cpu-share <F>` | `moe_cache_cpu_share` | saved preset | Share of expert cache misses computed on the CPU instead of copied to the GPU. Clamped to `0.0`-`1.0`. |
| `--moe-direct-io <auto\|on\|off>` | `moe_direct_io` | saved preset | Direct I/O streaming of experts from NVMe (`LLAMA_MOE_CACHE_DIRECT_IO`). |
| `--moe-pin-mib <MIB>` | `moe_pin_mib` | saved preset | GPU memory in MiB for permanently pinned hot MoE experts (Enif `llama.cpp` fork; `0` disables). |
| `--moe-pin-warmup <N>` | `moe_pin_warmup` | saved preset | Tokens observed before freezing online-learned pinned experts when no saved stats profile exists yet. |
| `--moe-expert-stats` | `moe_expert_stats` | saved preset | Record per-layer MoE expert selection counts under `<data dir>/moe-stats/` for future preloading. |

For what these settings do and when to change them, see [Load presets](presets.md) and [MoE models](moe.md). Fields without a flag (batch sizes, threads, parallel slots, speculative decoding, sampling, extra arguments and so on) come from the server's saved preset unchanged.

Things to know:

- **Partial names work.** The server resolves the name first and then uses the saved preset of the model it matched. A name that matches no model, or several, fails with a "No local model matches" error; use the full id then.
- **Extra llama-server arguments** can only be changed by admins. `enif load` never sends them, so it keeps whatever the server's saved preset has.

```bash
# Load with the saved preset
enif load qwen3-30b-a3b-Q4_K_M

# Long context with a compact KV cache
enif load qwen3-30b-a3b-Q4_K_M --ctx 65536 --kv-quant q8-0

# MoE model on a 16 GB card: experts of the first 20 layers in RAM, 4 GiB expert cache
enif load gpt-oss-120b-MXFP4 --moe-offload first-n --moe-cpu-layers 20 --moe-cache-mib 4096
```

## enif unload

Unloads one model, or all models, and frees their GPU memory (`POST /enif/models/unload`).

```text
enif unload <MODEL>
enif unload --all
```

| Argument / flag | Default | Meaning |
|---|---|---|
| `<MODEL>` | - | Model id of a loaded model. |
| `--all` | off | Unload every loaded model. |

Give either a model or `--all`; with neither the command fails with exit code 1. Unloading a model that is not loaded fails with a "not found" error.

```bash
enif unload qwen3-30b-a3b-Q4_K_M
enif unload --all
```

## enif tune

Runs **auto-tune** on the server: Enif loads the model several times with different settings, measures prompt processing and reply speed for each, and lists the results. You can then save one as the model's preset. The saved preset runs first as the reference. For dense models it also tries micro-batch sizes 512, 1024 and 2048; for MoE models micro-batch sizes 512, 2048 and 4096, a few more and fewer expert layers in system RAM, and the expert cache on or off. A run takes several minutes, needs an idle server, and stops by itself when other requests arrive. Afterwards the model is loaded or unloaded as it was before. See [Load presets](presets.md) for the background.

```text
enif tune <MODEL> [--apply <CHOICE>]
enif tune --status
enif tune --stop
enif tune --apply <CHOICE>
```

| Argument / flag | Default | Meaning |
|---|---|---|
| `<MODEL>` | - | Model to tune: its id or a part of it that matches exactly one model. Starts a run and follows it live. |
| `--status` | off | Shows the current or last run with all results. Cannot be combined with `--stop` or `--apply`. |
| `--stop` | off | Stops the running run and returns when the model is back as it was. Cannot be combined with `--apply`. |
| `--apply <CHOICE>` | none | Saves a result as the model's preset. `CHOICE` is `best` (or `overall`), `replies`, `prompts`, or a result number from the list (starting at 1). With `<MODEL>` the result is saved when the run finishes successfully; without it, the result is taken from the current or last run. |

What the choices mean:

| Choice | Picks |
|---|---|
| `best`, `overall` | The best combination of prompt and reply speed compared with the saved preset |
| `replies` | The fastest reply generation (tokens per second while writing) |
| `prompts` | The fastest prompt processing (matters for long prompts and agents) |
| `3` | Result number 3 from the list |

While a run is followed, each finished trial is printed with its settings and speeds, compared with the saved preset:

```text
Auto-tuning qwen3-30b-a3b-Q4_K_M with about 7 settings. This takes a few minutes; it stops if other requests arrive.
Press Ctrl+C to stop.

[1/7] micro-batch 512, experts of 8 layers in RAM, expert cache off: prompts 1210 tok/s, replies 41.3 tok/s  [current preset]
[2/7] micro-batch 2048, experts of 8 layers in RAM, expert cache off: prompts 1850 tok/s (+53%), replies 40.9 tok/s
...
Best overall:    #2  micro-batch 2048, experts of 8 layers in RAM, expert cache off
Fastest replies: #1  micro-batch 512, experts of 8 layers in RAM, expert cache off
Fastest prompts: #5  micro-batch 4096, experts of 6 layers in RAM, expert cache off

Save one as the model's preset with: enif tune --apply best   (or replies, prompts, or a result number)
```

Ctrl+C while following sends a stop request and keeps following until the server has put the model back. A saved result takes effect the next time the model loads.

Exit codes: `0` when the run finished or was stopped, `1` when no setting could be measured, a run is already in progress, the server is busy, or the model is not found (or the name matches several models).

```bash
enif tune qwen3-30b                # run and follow it live
enif tune qwen3-30b --apply best   # run, then save the best overall result
enif tune --status                 # show the current or last run
enif tune --apply 3                # save result 3 of the last run
enif tune --stop                   # stop a run started from the web UI or another shell
```

`enif tune` uses the management API (`/api/tune`), so it needs the web UI and API enabled on the server (`[web] enabled = true`, the default).

## enif quantize

Quantizes a local GGUF model on the running server (`POST /api/convert`) and follows live progress until completion. Pass `--plan` to print the recommended quantization, estimated output and scratch disk size, fit, tensor rules and warnings without starting a job.

```text
enif quantize <MODEL> [--quant <QUANT>] [--recipe <fit-server|standard|smart-moe-dynamic>]
              [--imatrix] [--calibration-file <PATH>] [--threads <N>]
              [--allow-requantize] [--delete-source] [--output <NAME>] [--node <WORKER>] [--plan]
```

| Flag | Meaning |
|---|---|
| `<MODEL>` | Local GGUF model id to quantize. |
| `--quant <QUANT>` | Target quantization (for example `Q4_K_M`, `Q5_K_M`, `IQ4_XS`). Defaults `--recipe` to `standard` when omitted. |
| `--recipe <RECIPE>` | `fit-server` (auto-selects the highest quality that fits), `standard`, or `smart-moe-dynamic` (keeps sensitive MoE tensors at `Q6_K`). |
| `--imatrix` | Compute an importance matrix with `llama-imatrix` before quantizing. |
| `--calibration-file <PATH>` | Server path to a calibration text file for `llama-imatrix` (implies `--imatrix`, Admin only). |
| `--threads <N>` | Worker thread count. |
| `--allow-requantize` | Allow requantizing a source model already below `Q8_0`. |
| `--delete-source` | Delete the source GGUF after the output is verified (Admin only). |
| `--output <NAME>` | Override the output model base name. |
| `--node <WORKER>` | Forward the quantization or plan request to an online cluster worker node. |
| `--plan` | Print the plan and pre-flight estimate without running. |

```bash
enif quantize qwen3-30b-a3b-Q8_0 --plan
enif quantize qwen3-30b-a3b-Q8_0 --quant IQ4_XS --recipe smart-moe-dynamic --imatrix
```

## enif convert

Converts Hugging Face or server-local Safetensors checkpoints to GGUF or MLX format on the running server, and manages optional converter toolchains.

```text
enif convert gguf <SOURCE> [--local] [--revision <REV>] [--out-type <q8_0|bf16|f16|f32>]
                  [--quant <QUANT>] [--recipe <fit-server|standard|smart-moe-dynamic>]
                  [--imatrix] [--calibration-file <PATH>] [--threads <N>]
                  [--keep-intermediate] [--keep-source] [--output <NAME>] [--node <WORKER>] [--plan]

enif convert mlx <SOURCE> [--local] [--revision <REV>] [--bits <2|3|4|6|8>] [--group-size <32|64|128>]
                 [--dtype <float16|bfloat16|float32>] [--keep-source] [--output <NAME>] [--node <WORKER>] [--plan]

enif convert status [--node <WORKER>]
enif convert stop [--node <WORKER>]
enif convert tools [--node <WORKER>]
enif convert install <gguf|mlx> [--node <WORKER>]
```

- `gguf` converts a Safetensors repository (or local directory with `--local`, Admin only) using `uv` and `convert_hf_to_gguf.py`. Pass `--revision <REV>` to pin a Hugging Face branch, tag, or commit. When `--quant` or `--recipe` is set, the intermediate GGUF is quantized afterward and removed unless `--keep-intermediate` is passed.
- `mlx` converts a Safetensors checkpoint into a quantized MLX directory using `uv` and `mlx-lm` (supports `--revision <REV>` for Hub sources). Available on Apple Silicon macOS only.
- `status`, `stop`, `tools` and `install` inspect or cancel the active job, list installed converter tools, and install the `gguf` or `mlx` toolchain (Admin only).

```bash
enif convert tools
enif convert install gguf
enif convert gguf Qwen/Qwen2.5-7B-Instruct --quant Q4_K_M --imatrix
enif convert mlx Qwen/Qwen2.5-7B-Instruct --bits 4 --group-size 64
```

## enif rpc-worker

Starts a `llama.cpp` RPC worker process (`rpc-server`) so a remote Enif primary can split a single large model across this machine's GPU VRAM.

```text
enif rpc-worker [--host <HOST>] [--port <PORT>] [--mem-mib <MIB>]
```

| Flag | Environment variable (Docker) | Default | Meaning |
|---|---|---|---|
| `--host <HOST>` | `ENIF_RPC_HOST` | `0.0.0.0` | Address to bind (use a private network/VPN interface such as `ens1`) |
| `--port <PORT>` | `ENIF_RPC_PORT` | `50052` | TCP port for RPC traffic |
| `--mem-mib <MIB>` | `ENIF_RPC_MEM_MIB` | auto | Optional VRAM cap in MiB exposed to the primary |

> **Security:** RPC workers have no built-in authentication or encryption. Never expose port `50052` to the public internet. See [Cloud deployment](cloud-deployment.md#combining-multiple-pods-cluster-routing-vs---rpc).

## enif search

Searches the Hugging Face Hub for repositories with GGUF files, sorted by downloads. Runs on this machine; uses `hf_token` from `config.toml` if set.

```text
enif search <QUERY> [--format <gguf|safetensors|mlx>] [--limit <N>]
```

| Argument / flag | Default | Meaning |
|---|---|---|
| `<QUERY>` | required | Search text. A full repository id (`org/name`, no spaces) is also looked up directly and listed first. |
| `--format <FMT>` | `gguf` | Repository format filter: `gguf`, `safetensors`, or `mlx` (shows repository size for `safetensors` and `mlx`). |
| `--limit <N>` | `12` | Number of results, between 1 and 50. |

```bash
enif search "qwen3 30b"
enif search bartowski/Qwen_Qwen3-30B-A3B-GGUF --limit 5
```

## enif pull

Downloads a GGUF model from Hugging Face into `models_dir` on this machine, with resume of interrupted downloads and SHA-256 verification.

```text
enif pull <REPO> [--quant <QUANT>]
```

| Argument / flag | Default | Meaning |
|---|---|---|
| `<REPO>` | required | Repository id, for example `bartowski/Qwen_Qwen3-30B-A3B-GGUF`. |
| `--quant <QUANT>` | first available of `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, else the first file | Quantization to download, case-insensitive (`Q4_K_M`, `q6_k`, `IQ4_XS`, ...). Matches the file's quantization label or any part of its name. |

Before downloading it prints the chosen file, its size and the estimated fit for this machine with `[default_preset]`. All parts of a split model are downloaded into `<models_dir>/<org>/<repo>/`; unfinished parts keep a `.part` suffix until they are complete. Vision projectors (`mmproj`) and MTP draft files in the repository are not downloaded by this command; download them from the web UI's model browser. Gated repositories need `hf_token` in [`config.toml`](configuration.md#top-level-settings).

When the download is done, the CLI asks the server at `--server-url` to rescan its model folders (`POST /api/models/rescan`, operator access, 20-second timeout). If that works it prints that the running server now lists the model; if there is no server or no access, the rescan is skipped silently. The server must use the same models folder for the new model to appear.

```bash
enif pull bartowski/Qwen_Qwen3-30B-A3B-GGUF
enif pull bartowski/Qwen_Qwen3-30B-A3B-GGUF --quant Q6_K
```

On a system install, download as the service user so the files land in its models folder with the right owner:

```bash
sudo -u enif ENIF_HOME=/var/lib/enif enif pull bartowski/Qwen_Qwen3-30B-A3B-GGUF
```

## enif hw

Prints what Enif detects on this machine: operating system and architecture, CPU model and core counts, used, total and available RAM, the recommended llama.cpp backend, and every GPU with vendor, VRAM use and whether it is integrated or discrete.

```text
enif hw
```

```text
OS / Arch : linux / x86_64
CPU       : AMD Ryzen 9 7950X 16-Core Processor (16 physical / 32 logical cores)
System RAM: 9.12 GiB used / 62.45 GiB total (53.33 GiB available)
Backend   : NVIDIA CUDA
GPUs:
  [0] NVIDIA GeForce RTX 4090 (NVIDIA) | VRAM: 1.21 GiB used / 23.99 GiB total | Discrete
```

## enif health

Calls `GET <server-url>/health` with a 4-second timeout, prints `ok` and exits `0` when the server answers with a success status. Otherwise it prints the error and exits `1`. It sends no credentials and needs none.

```text
enif health
```

The Docker images use it as their health check:

```bash
enif --server-url http://127.0.0.1:1234 health
```

## enif runtime

Manages the `llama.cpp` (`llama-server`), `whisper.cpp` (`whisper-server`), `stable-diffusion.cpp` (`sd-server`), managed ONNX Runtime (`microsoft/onnxruntime` CPU/CUDA/CoreML/DirectML + Silero VAD), and Apple Silicon MLX (`enif runtime install --engine mlx`, sharing the `mlx-lm` / `mlx-vlm` environment from `enif convert install mlx`) binaries that Enif starts for each model. These commands work on this machine's runtime folder (`runtime_dir`) and do not contact the server. See [Installation](installation.md) for choosing a backend.

### enif runtime status

Shows the active binaries Enif would use for `llama.cpp`, `whisper.cpp`, `stable-diffusion.cpp`, and ONNX Runtime, checking the configured custom path first, then managed builds in `runtime_dir`, then `PATH` (or `ORT_DYLIB_PATH` for ONNX Runtime).

```text
enif runtime status
```

```text
Found llama-server:
  Path    : /var/lib/enif/runtime/cuda/b13171/llama-server
  Backend : NVIDIA CUDA
  Source  : Managed
  Release : b13171
```

`Source` is `Managed` (installed by Enif), `Custom` (`custom_llama_server_path`) or `SystemPath` (found on `PATH`). Without a binary it prints the recommended backend and suggests `enif runtime install`.

### enif runtime install

Downloads a prebuilt release for `llama.cpp`, `whisper.cpp`, `stable-diffusion.cpp`, or ONNX Runtime matching this OS, CPU architecture, and backend from GitHub and activates it.

```text
enif runtime install [--engine <llama|whisper|sd|onnx>]
                     [--backend <auto|cuda|vulkan|rocm|metal|cpu>]
                     [--channel <official|enif-fork>] [--build <TAG>]
```

| Flag | Default | Meaning |
|---|---|---|
| `--engine <…>` | `llama` | Engine to install: `llama` (`llama.cpp`), `whisper` (`ggml-org/whisper.cpp`), `sd` (`leejet/stable-diffusion.cpp`), or `onnx` (`microsoft/onnxruntime` + Silero VAD v6.3). |
| `--backend <…>` | `auto` | Backend to install. `auto` follows `backend_preference` from `config.toml`; when that is `auto` too, it uses the backend recommended for the detected hardware (see `enif hw`). |
| `--channel <…>` | `runtime_channel` from `config.toml` (`official`) | Release repository for `llama`: `official` (`ggml-org/llama.cpp`) or `enif-fork` (`rennerdo30/llama.cpp`, adds hot-expert pinning, expert profiling, and Linux CUDA builds). Saves the channel for future updates. |
| `--build <TAG>` | `runtime_build` from `config.toml`, else the newest release | Build tag to install, for example `b13171` or `enif-b1`. For `llama`, also saves the tag as `runtime_build` (the pin), like the build field in the web UI. |

Each build goes into its own folder, `<runtime_dir>/<backend>/<tag>/`. The new build becomes active only after `llama-server --version` runs successfully; if it cannot start on this system (for example because the system C library is too old), the previously active build stays active and the command fails with the reason. The build that was active before is kept for rollback; older builds are removed.

Models that are already loaded keep running on the build they started with. Unload and reload them, or restart `enif serve`, to switch them over.

On Linux x86_64, some llama.cpp releases have no CUDA build. `--backend cuda` then installs the release's Vulkan build (it runs on NVIDIA GPUs too) into `<runtime_dir>/vulkan/<tag>/`, logs a warning, and reports the runtime as Vulkan.

```bash
enif runtime install
enif runtime install --backend vulkan
enif runtime install --channel enif-fork
enif runtime install --backend cuda --build b13171
enif runtime install --engine whisper
enif runtime install --engine sd
enif runtime install --engine onnx
```

`--build` pins the build: the command saves it as `runtime_build` in [`config.toml`](configuration.md#top-level-settings) and prints `Pinned build <tag>`. Later installs without `--build`, and the web UI's install button, then install that build until you change or clear the pin. A server that is already running reads the pin only after a restart.

### enif runtime rollback

Switches the active build of an engine and backend back to the one that was active before the last install, and prints the new active build. Fails if there is no previous build.

```text
enif runtime rollback [--engine <llama|whisper|sd|onnx>] [--backend <auto|cuda|vulkan|rocm|metal|cpu>]
```

| Flag | Default | Meaning |
|---|---|---|
| `--engine <…>` | `llama` | Engine whose build to roll back (`llama`, `whisper`, `sd`, or `onnx`). |
| `--backend <…>` | `auto` | Backend whose build to roll back. `auto` follows `backend_preference` from `config.toml`, else the recommended backend for this hardware. |

The command prints `Active <backend> runtime is now <tag>. Models loaded from now on use it; loaded models keep their build until they reload.` Unload and reload loaded models (or restart `enif serve`) to move them to the restored build.

## enif user

Manages the accounts that sign in to the web UI and management API. The commands edit `auth.json` in the data directory directly, so they also work when the server is stopped or the web UI is unreachable. A running server notices the change within about two seconds. Run them with the same `ENIF_HOME` as the server, preferably as the user that owns the data directory. Running them as root on a system install is safe too: a rewritten `auth.json` keeps the owner of the previous file (or of its folder), so the service can still read it.

Roles: `viewer` (read-only), `operator` (also loads models, downloads and inference) and `admin` (everything, including settings, users and keys). Role names are case-insensitive. See [Security](security.md) for the full permission list.

Usernames are 1-64 characters of letters, digits, `.`, `_`, `-` or `@`, and are matched case-insensitively. Passwords need at least 8 characters.

### enif user list

```text
enif user list
```

Prints username, role, status (`active` or `disabled`) and last sign-in (UTC) for each account.

### enif user add

Creates an account.

```text
enif user add <USERNAME> [--role <admin|operator|viewer>] [--password-stdin]
```

| Argument / flag | Default | Meaning |
|---|---|---|
| `<USERNAME>` | required | Name of the new account. |
| `--role <ROLE>` | `viewer` | Role of the account. |
| `--password-stdin` | off | Read the password from the first line of standard input. Without it, a random 20-character password is generated and printed once. |

Creating the first account ends first-run setup: from then on, loopback clients need to sign in too (or use the local admin token).

```bash
# First admin on a fresh server (prints a generated password)
enif user add admin --role admin

# Password from a secret store instead of the terminal
printf '%s\n' "$ALICE_PASSWORD" | enif user add alice --role operator --password-stdin

# System install and Docker
sudo -u enif ENIF_HOME=/var/lib/enif enif user add admin --role admin
docker exec enif enif user add admin --role admin
```

### enif user passwd

Sets a new password and signs the account out of all browser sessions.

```text
enif user passwd <USERNAME> [--password-stdin]
```

| Argument / flag | Default | Meaning |
|---|---|---|
| `<USERNAME>` | required | Account to change. |
| `--password-stdin` | off | Read the new password from the first line of standard input. Without it, a random password is generated and printed. |

This also gives a password to an account that was created by single sign-on or proxy authentication.

### enif user role

Changes an account's role.

```text
enif user role <USERNAME> <admin|operator|viewer>
```

```bash
enif user role alice admin
```

If single sign-on or proxy authentication maps groups to roles, the mapping is applied again at the user's next sign-in and can override this.

### enif user disable

Disables an account and signs it out everywhere, or enables it again.

```text
enif user disable <USERNAME> [--undo]
```

| Argument / flag | Default | Meaning |
|---|---|---|
| `<USERNAME>` | required | Account to change. |
| `--undo` | off | Enable the account again. |

API keys that a disabled user created stop working until the account is enabled again.

### enif user remove

Deletes an account, its sessions, and every API key it created.

```text
enif user remove <USERNAME>
```

The last enabled admin cannot be demoted, disabled or removed; `role`, `disable` and `remove` fail with "At least one enabled admin must remain".

## enif apikey

Manages API keys. Clients send a key as `Authorization: Bearer enif_…` or `x-api-key: enif_…`. Like `enif user`, these commands edit `auth.json` directly and a running server picks up changes within about two seconds.

| Scope | Allows |
|---|---|
| `inference` | Only the `/v1` API (chat, completions, embeddings, messages). Use it for applications. |
| `viewer` | Read-only management access (status, models, logs). `/v1` only while it is open to everyone. |
| `operator` | `/v1` plus loading, unloading, downloads, presets and auto-tune. |
| `admin` | Everything, including settings, users and keys. |

Creating the first `inference` key turns on key checking for `/v1`: from then on every `/v1` request needs a valid key (or a signed-in session). See [Security](security.md).

### enif apikey list

```text
enif apikey list
```

Prints id, name, scope, the first characters of the key and the expiry date for each key. The full secret is never stored, so it cannot be shown again.

### enif apikey create

Creates a key and prints the secret once.

```text
enif apikey create <NAME> [--scope <inference|viewer|operator|admin>] [--expires-days <DAYS>]
```

| Argument / flag | Default | Meaning |
|---|---|---|
| `<NAME>` | required | A label for the key, for example the application or person using it. |
| `--scope <SCOPE>` | `inference` | What the key may do (table above). |
| `--expires-days <DAYS>` | never | Days until the key expires, at most 3650. `0` or a negative number means no expiry. |

Keys created with the CLI belong to no user, so they keep their scope regardless of any account's role.

```bash
# Key for Open WebUI or another app
enif apikey create open-webui

# Key a cluster master uses to reach this worker
enif apikey create cluster-master --scope operator

# Short-lived admin key for a script
enif apikey create migration --scope admin --expires-days 7
```

### enif apikey revoke

Deletes a key by id or by name. Names need not be unique: if several keys have the name you give, the command revokes nothing and fails with ``<n> keys are named '<name>'; revoke one by its id (see `enif apikey list`)``.

```text
enif apikey revoke <ID-OR-NAME>
```

```bash
enif apikey revoke open-webui
enif apikey revoke 6f1c2b8e-0d4a-4c7e-9a51-3b2f7d9e8c10
```

## enif service

Installs `enif serve` as a background service that starts at boot or login and restarts after a crash: systemd on Linux, launchd on macOS, or a Windows Task Scheduler task (`Enif Server`) on Windows.

### enif service install

```text
enif service install [--user] [--host <HOST>] [--port <PORT>]
```

| Flag | Default | Meaning |
|---|---|---|
| `--user` | off | Linux: install a per-user systemd service instead of a system service. Ignored on macOS (always per user). |
| `--host <HOST>` | `0.0.0.0` | Address the service listens on. Note that this default exposes Enif to your network, unlike `enif serve`. |
| `--port <PORT>` | `1234` | Port the service listens on. |

The service runs `<path of this enif binary> serve --host <HOST> --port <PORT>`, so install the binary at its final location first.

**Linux, system service** (run with `sudo`):

- Creates a system user `enif` with home `/var/lib/enif` if it does not exist, makes it the owner of `/var/lib/enif`, and adds it to the `video` and `render` groups where they exist (GPU access).
- Writes `/etc/systemd/system/enif.service`, which runs as `enif` with `ENIF_HOME=/var/lib/enif`, `Restart=on-failure`, `NoNewPrivileges=true`, `ProtectSystem=full` and `ProtectHome=read-only`.
- Runs `systemctl daemon-reload` and `systemctl enable --now enif.service`.

**Linux, `--user`:** writes `~/.config/systemd/user/enif.service` (or under `$XDG_CONFIG_HOME`), using your normal data directory, and enables it with `systemctl --user`. Run `loginctl enable-linger $USER` so it keeps running after you log out.

**macOS:** writes the LaunchAgent `~/Library/LaunchAgents/dev.rennerdo30.enif.plist`, loads it with `launchctl bootstrap`, and logs to `~/Library/Logs/Enif/enif.log`. It runs in your login session, where Metal is available, and restarts after a crash. To start Enif at boot, turn on automatic login. Running `install` again replaces the previous agent.

After installing, the command prints how to find the first-run setup token:

```bash
journalctl -u enif | grep -i 'setup token'          # system service
journalctl --user -u enif | grep -i 'setup token'   # --user service
grep -i 'setup token' ~/Library/Logs/Enif/enif.log  # macOS
```

Examples:

```bash
sudo enif service install                         # whole machine, port 1234 on all interfaces
sudo enif service install --host 127.0.0.1        # only reachable through a local reverse proxy
enif service install --user --port 8080           # per-user service on Linux
```

### enif service uninstall

Stops, disables and removes the service. Models, settings and accounts are kept; on Linux the `enif` user and `/var/lib/enif` stay as well.

```text
enif service uninstall [--user]
```

| Flag | Default | Meaning |
|---|---|---|
| `--user` | off | Linux: remove the per-user service instead of the system service. |

### enif service status

Shows the service status: `systemctl [--user] status --no-pager enif.service` on Linux, `launchctl print gui/<uid>/dev.rennerdo30.enif` on macOS.

```text
enif service status [--user]
```

| Flag | Default | Meaning |
|---|---|---|
| `--user` | off | Linux: show the per-user service. |

On Linux the command exits with code `1` and the message `the Enif service is not running` when `systemctl status` reports the service as not running, so scripts can check the exit code.

## Data directory and ENIF_HOME

Every command that touches files (`serve`, `ls`, `pull`, `runtime`, `user`, `apikey`, and the local admin token lookup) uses the same locations:

| | Linux | macOS | Windows |
|---|---|---|---|
| `config.toml` | `~/.config/enif/` | `~/Library/Application Support/dev.rennerdo30.enif/` | `%APPDATA%\rennerdo30\enif\config\` |
| Data directory | `~/.local/share/enif/` | `~/Library/Application Support/dev.rennerdo30.enif/` | `%LOCALAPPDATA%\rennerdo30\enif\data\` |

On Linux, `XDG_CONFIG_HOME` and `XDG_DATA_HOME` replace `~/.config` and `~/.local/share` when set.

Set `ENIF_HOME` to put everything (config, accounts, models, runtimes, logs) in one directory instead. The system service and the Docker images use `ENIF_HOME=/var/lib/enif`. Commands you run by hand against such an install need the same value. Details: [Configuration](configuration.md#where-the-file-lives).

## Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `ENIF_SERVER_URL` | control commands | Default for `--server-url`. |
| `ENIF_API_KEY` | control commands | Default for `--api-key`. |
| `ENIF_HOME` | all commands | One directory for config and data instead of the per-user OS folders. |
| `ENIF_OIDC_CLIENT_SECRET` | `serve` | Single sign-on client secret; overrides `auth.oidc.client_secret`. See [Configuration](configuration.md#authoidc). |
| `RUST_LOG` | all commands | Log filter, for example `enif=debug,enif_server=debug,enif_runtime=debug`. Default: `enif=info,enif_server=info,enif_runtime=info,warn`. |
| `XDG_CONFIG_HOME`, `XDG_DATA_HOME` | all commands (Linux) | Base folders for the default config and data locations. |
| `ENIF_AUTO_RUNTIME` | Docker entrypoint | Backend to install on first container start (`cuda`, `vulkan`, `rocm`, `cpu`), or `off`. See [Installation](installation.md). |

## Logging

All commands log to the console. `enif serve` also writes daily rotated files named `enif.<date>.log` to `<data dir>/logs` and keeps the newest 14. Set `RUST_LOG` to change the detail level:

```bash
RUST_LOG=enif=debug,enif_server=debug,enif_runtime=debug enif serve
```

For log locations under systemd, Docker and launchd, see [Operations](operations.md).
