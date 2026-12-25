# Configuration reference

Enif keeps its settings in one TOML file, `config.toml`. This page lists where that file lives, every section and field with its type, default and meaning, and which values are secrets. You need it when you run Enif headless, provision it with automation, or want to know exactly what a setting in the web UI or desktop app changes.

Most people never edit the file by hand: the web UI (Settings, Providers, Routing, Cluster, the preset studio) and the desktop app write it for you. Everything here can also be set there.

## Where the file lives

Without `ENIF_HOME`, Enif uses the per-user folders of the operating system:

| OS | `config.toml` | Data directory |
|---|---|---|
| Linux | `~/.config/enif/config.toml` | `~/.local/share/enif/` |
| macOS | `~/Library/Application Support/dev.rennerdo30.enif/config.toml` | `~/Library/Application Support/dev.rennerdo30.enif/` |
| Windows | `%APPDATA%\rennerdo30\enif\config\config.toml` | `%LOCALAPPDATA%\rennerdo30\enif\data\` |

On Linux, `$XDG_CONFIG_HOME` and `$XDG_DATA_HOME` replace `~/.config` and `~/.local/share` when they are set to absolute paths.

### ENIF_HOME

Set the environment variable `ENIF_HOME` to a directory and Enif keeps **everything** below it: `$ENIF_HOME/config.toml` plus all data. This is how headless installs work:

| Install | `ENIF_HOME` |
|---|---|
| `enif service install` (Linux system service) | `/var/lib/enif` |
| `install.sh --system` | `/var/lib/enif` |
| Docker images | `/var/lib/enif` (the volume) |

Every `enif` command reads `ENIF_HOME`, so commands you run by hand against such an install need the same value, as the same user:

```bash
sudo -u enif ENIF_HOME=/var/lib/enif enif user list
```

An empty `ENIF_HOME` is treated as unset.

### What else is in the data directory

| Path | Contents |
|---|---|
| `config.toml` | Settings (only here when `ENIF_HOME` is set; otherwise in the config folder above) |
| `auth.json` | Accounts, password hashes, API key hashes and browser sessions. Managed with the web UI or [`enif user` / `enif apikey`](cli.md#enif-user), never by hand. |
| `local-admin.token` | Random admin token written by each server start, used by the CLI on the same machine. See [CLI authentication](cli.md#how-the-cli-reaches-and-authenticates-to-a-server). |
| `models/` | Default `models_dir`. Downloads go to `models/<org>/<repo>/`. |
| `runtime/` | Default `runtime_dir`: llama.cpp builds, one folder per backend and build. |
| `logs/` | Daily log files of `enif serve`, kept 14 days. |
| `usage/` | Usage statistics, one file of hourly totals per day. |
| `vram-learned.json` | GPU memory each model really used with a given preset, used for planning. |

## How Enif reads and writes the file

- **Read once at startup.** `enif serve`, the desktop app and each CLI command read the file when they start. Changes you make in an editor while the server runs are not picked up, and the server can overwrite them the next time someone saves settings in the web UI. Stop the server, edit, start it again.
- **Everything is optional.** A missing file means all defaults. A missing section or field gets its built-in default (listed below).
- **Unknown keys are ignored.** A misspelled field name is silently ignored and the default is used. Compare names with this page when a setting has no effect.
- **A syntax or type error discards the whole file.** If the file cannot be parsed (bad TOML, a string where a number belongs, an unknown enum value such as `moe_offload = "first-n"`), Enif copies the broken file to `config.invalid-YYYYMMDD-HHMMSS.toml` (UTC time) in the same folder, logs `Failed to read config at <path>: …; using defaults. The file was copied to <copy>` and starts with **all defaults**. If an admin then saves settings, the defaults overwrite `config.toml`, but your settings survive in the copy: fix the error there and put it back as `config.toml` while Enif is stopped. Check the log after editing.
- **Saving rewrites the file.** When the web UI or the desktop app saves, Enif writes the complete current configuration in its own layout. Comments and your ordering are lost. It writes atomically (temporary file, then rename) and with owner-only permissions (`0600`) on Linux and macOS. The new file keeps the owner of the file it replaces (or of its folder when there was none), so a command run as root does not lock the service user out.
- **`enif serve` flags apply to that run only.** `--host`, `--port`, `--cors`, `--api-key`, `--jit` and `--idle-ttl` override the file while the server runs and are never saved. When someone saves settings during that run, each of these fields that still holds its flag value is written with the file's value; a field that was changed after the start is written as changed. See [`enif serve`](cli.md#enif-serve).
- **The desktop app and `enif serve` share the file** when they run as the same user without `ENIF_HOME`.

TOML basics that matter here: plain keys at the top of the file belong to the top level, and every key after a `[section]` header belongs to that section until the next header. So put the [top-level settings](#top-level-settings) first. Model ids with `/`, `.` or `:` must be quoted in table names: `[model_presets."bartowski/Qwen_Qwen3-30B-A3B-GGUF/Qwen_Qwen3-30B-A3B-Q4_K_M"]`. On Windows, write paths with single quotes (`'D:\models'`) or forward slashes (`"D:/models"`); in double quotes a backslash starts an escape sequence.

## Secrets

These fields hold credentials. The management API never returns them; the web UI only shows whether they are set.

| Field | What it is | Environment variable |
|---|---|---|
| `hf_token` | Hugging Face access token | none |
| `server.api_key` | Shared API key for `/v1` and operator control | none (or `enif serve --api-key`) |
| `auth.oidc.client_secret` | OpenID Connect client secret | `ENIF_OIDC_CLIENT_SECRET` (overrides the file) |
| `providers[].api_key` | Key for an external model API | none |
| `cluster.nodes[].api_key` | API key the master uses on a worker | none |

Recommendations:

- Prefer `ENIF_OIDC_CLIENT_SECRET` over `client_secret` in the file, for example in the systemd unit (`Environment=` or an `EnvironmentFile=` readable only by root) or as a Docker secret or environment entry.
- If you create `config.toml` yourself, restrict it: `chmod 600 config.toml` and make the service user its owner. Enif sets these permissions whenever it writes the file and keeps the existing owner.
- Do not commit the file to version control, and leave it out of backups that other people can read.
- Prefer named API keys (`enif apikey create`) over `server.api_key`: they can be revoked one by one and are stored only as hashes in `auth.json`.

See [Security](security.md) for the full picture.

## Top-level settings

These keys stand at the top of the file, before any `[section]`.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `models_dir` | path | `<data dir>/models` | Main model folder. Scanned recursively for `.gguf` files; `enif pull` and web UI downloads go here. |
| `extra_model_dirs` | list of paths | `[]` | More folders to scan, for example a second disk or another tool's model folder. Models there are listed and loaded but nothing is downloaded into them. |
| `runtime_dir` | path | `<data dir>/runtime` | Where Enif installs llama.cpp builds (`<runtime_dir>/<backend>/<build>/`). |
| `custom_llama_server_path` | path | none | Use this `llama-server` binary instead of the managed builds, for example one you compiled yourself. Ignored if the file does not exist. |
| `custom_whisper_server_path` | path | none | Use this `whisper-server` binary instead of the managed `whisper.cpp` build. |
| `custom_sd_server_path` | path | none | Use this `sd-server` binary instead of the managed `stable-diffusion.cpp` build. |
| `custom_onnx_runtime_path` | path | none | Use this ONNX Runtime shared library (`onnxruntime.dll`, `libonnxruntime.so`, `libonnxruntime.dylib`) instead of the managed ONNX Runtime install. |
| `custom_mlx_python_path` | path | none | Use this Python executable (with `mlx-lm` installed) for Apple Silicon MLX serving and conversion instead of the managed virtual environment. |
| `runtime_channel` | `"official"` or `"enif_fork"` | `"official"` | Release repository for `enif runtime install` and the web UI: `"official"` (`ggml-org/llama.cpp`) or `"enif_fork"` (`rennerdo30/llama.cpp`, adds hot-expert pinning, expert profiling, and Linux CUDA builds). |
| `runtime_build` | string | none | llama.cpp build to install, for example `"b13171"` or `"enif-b1"`. Used by `enif runtime install` and the web UI's install button when no build is given. None means the newest release. |
| `backend_preference` | `"auto"`, `"cuda"`, `"vulkan"`, `"rocm"`, `"metal"`, `"cpu"` | `"auto"` | Which installed llama.cpp backend to run. `auto` picks the one recommended for the detected GPUs. |
| `hf_token` | string, **secret** | none | Hugging Face token for gated repositories and higher rate limits. Used by search and downloads. |

How Enif finds `llama-server`: `custom_llama_server_path` first, then the active build for the resolved backend in `runtime_dir`, then any other installed backend, then `llama-server` on `PATH`. See [Installation](installation.md).

## [server]

The HTTP server: address, access and scheduling.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `host` | string | `"127.0.0.1"` | Address to listen on. `"127.0.0.1"` is this machine only; `"0.0.0.0"` is every IPv4 interface. |
| `port` | integer | `1234` | Port for `/v1`, `/api`, the web UI and `/health`. |
| `cors_enabled` | bool | `true` | Send permissive CORS headers on `/v1` so browser apps served from another origin can call the API. Does not affect `/api` or the web UI. |
| `api_key` | string, **secret** | none | One shared API key. When set, `/v1` requires a key, and this key is accepted for `/v1` and for control commands with operator rights. Prefer named keys. |
| `auto_recovery` | bool | `true` | Restart crashed local engines and attempt safe memory recovery. |
| `predictive_loading` | bool | `true` | Preload recurring models when idle with spare capacity. Requires `jit_load`. |
| `automatic_health_checks` | bool | `true` | Run periodic local inference checks. See [Automatic scheduling](scheduling.md#automatic-scheduling). |
| `jit_load` | bool | `true` | Load a library model automatically when a request names it, and list all library models in `/v1/models`. With `false`, only loaded models are served and listed. |
| `idle_ttl_secs` | integer | `1800` | Unload a model after this many seconds without running or queued requests. `0` keeps models loaded. |
| `max_loaded_models` | integer | `4` | Most models loaded at the same time, even when GPU memory is free. Values below 1 count as 1. |
| `auto_start_server` | bool | `true` | Desktop app: start the API server when the app opens. `enif serve` always starts it. |
| `reserve_mib_per_gpu` | integer | `0` | Minimum headroom per discrete GPU in MiB. Enif reserves at least 5% for the driver when VRAM scheduling is on. |
| `vram_aware_scheduling` | bool | `true` | Load a model next to others only when its estimated GPU memory fits; otherwise queue the request and swap models when running requests finish. With `false`, only `max_loaded_models` limits loading. |
| `queue_timeout_secs` | integer | `300` | How long a request may wait for a model swap before it fails with `503` and `Retry-After: 5`. Minimum 1. |
| `max_queue_length` | integer | `128` | Most requests waiting for a model swap; more get `429`. Minimum 1. |

Changing `host`, `port` or `cors_enabled` in the web UI needs a gateway restart, which the UI offers. See [Scheduling](scheduling.md) for how the queue and swaps work.

The CLI also uses `host` and `port` to find the server for `enif ps`, `load`, `unload` and `tune` (with `0.0.0.0` replaced by `127.0.0.1`).

## [web]

The browser UI and the management API on the same port.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | bool | `true` | Serve the web UI and `/api`. With `false` only `/v1`, `/health` and the CLI control routes (`/enif/*`) remain; `enif tune` and the rescan after `enif pull` then do not work. |
| `public_url` | string | none | The address users open, for example `"https://enif.example.com"`. Needed behind a reverse proxy to build the single sign-on callback URL (`<public_url>/api/auth/oidc/callback`). An `https://` value also marks cookies `Secure`. |
| `trust_proxy_headers` | bool | `false` | Believe `X-Forwarded-For` and `X-Forwarded-Proto` from the addresses in `trusted_proxies`, so Enif sees real client addresses and HTTPS. Turn on when a reverse proxy is in front. |
| `trusted_proxies` | list of IP addresses | `["127.0.0.1", "::1"]` | Reverse proxies whose forwarding headers (with `trust_proxy_headers`) and identity headers (with `[auth.proxy]`) are trusted. Exact addresses, no ranges. |
| `session_ttl_hours` | integer | `168` | How long a browser sign-in lasts (7 days). Minimum 1. |

See [Security](security.md) for reverse proxy examples.

## [auth]

Who may use the management UI and API, and whether `/v1` needs a key.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `local_login` | bool | `true` | Allow username and password sign-in for accounts stored on this server. |
| `require_api_key` | bool | `false` | Require an API key (or a signed-in session) for `/v1` even before any key exists. `/v1` also requires a key automatically once an `inference` key exists or `server.api_key` is set. |

The web UI refuses to save settings that turn off all three sign-in methods (`local_login`, `auth.oidc.enabled`, `auth.proxy.enabled`).

Accounts and API keys themselves are not in this file; they live in `auth.json`.

### [auth.oidc]

Single sign-on with any OpenID Connect provider (GitLab, Keycloak, Authentik, Microsoft Entra ID, Google and others). Enif uses the authorization code flow with PKCE.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | bool | `false` | Show the single sign-on button and accept sign-ins. |
| `display_name` | string | `"Single sign-on"` | Label on the sign-in button, for example `"GitLab"`. |
| `issuer_url` | string | `""` | Issuer URL; `<issuer_url>/.well-known/openid-configuration` must exist. For GitLab, the GitLab base URL. |
| `client_id` | string | `""` | Client (application) id from the provider. |
| `client_secret` | string, **secret** | none | Client secret. `ENIF_OIDC_CLIENT_SECRET` overrides it; prefer the variable. |
| `scopes` | list of strings | `["openid", "profile", "email"]` | Requested scopes. `openid` is added if missing. |
| `username_claim` | string | `"preferred_username"` | Claim used as the Enif username. Falls back to `preferred_username`, `nickname`, `email`, then `sub`. |
| `groups_claim` | string | `"groups"` | Claim with the user's groups (GitLab, Keycloak and Authentik use `groups`). |
| `allowed_groups` | list of strings | `[]` | Only members of at least one of these groups may sign in. Empty allows everyone the provider authenticates. |
| `admin_groups` | list of strings | `[]` | Members get the admin role. |
| `operator_groups` | list of strings | `[]` | Members get the operator role (if not admin). |
| `auto_create_users` | bool | `true` | Create an account on first sign-in. With `false`, only users already linked to this provider may sign in, plus accounts an admin created without a password under the same user name, which are linked at their first sign-in. See [Security](security.md#accounts-created-by-single-sign-on). |
| `default_role` | `"viewer"`, `"operator"`, `"admin"` | `"viewer"` | Role for new users, and for users in no mapped group. |

How roles work: as soon as `admin_groups` or `operator_groups` is non-empty, the provider decides the role at every sign-in (admin group, else operator group, else `default_role`), so removing someone from a group demotes them. With both lists empty, new users get `default_role` and an admin can change roles in Enif afterwards. Group names are compared exactly; GitLab sends group paths such as `ml-team/admins`.

Accounts are linked to the provider by its subject id. At a first sign-in, an account an admin created **without a password** under the same user name (ignoring case) and not yet linked is linked to the identity; this is how you pre-approve people with `auto_create_users = false`. An account that has a password is never taken over: with `auto_create_users = true` the new identity gets a free name like `alice-2` instead.

Register `<public_url>/api/auth/oidc/callback` as the redirect URI at the provider. Without `public_url`, Enif builds the URL from the address the browser used.

### [auth.proxy]

Sign-in by a reverse proxy that already authenticates users (oauth2-proxy, Authelia, Authentik outposts and similar) and passes the identity in headers.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | bool | `false` | Trust identity headers from the addresses in `web.trusted_proxies`. |
| `user_header` | string | `"X-Forwarded-User"` | Header with the username. Requests without it are treated as not signed in. |
| `email_header` | string | `"X-Forwarded-Email"` | Header with the email address (optional). |
| `groups_header` | string | `"X-Forwarded-Groups"` | Header with a comma-separated group list. |
| `admin_groups` | list of strings | `[]` | Groups that map to admin. |
| `operator_groups` | list of strings | `[]` | Groups that map to operator. |
| `auto_create_users` | bool | `true` | Create unknown users on their first request. |
| `default_role` | `"viewer"`, `"operator"`, `"admin"` | `"viewer"` | Role for new users and users in no mapped group. |

Role mapping works as for OIDC. Headers are trusted only when the TCP connection comes from an address in `web.trusted_proxies`. While this is on, never expose Enif's port directly; only the proxy may reach it. Turning it on also disables the first-run trust for loopback clients.

## [default_preset] and [model_presets."<id>"]

A **load preset** is the set of llama.cpp settings a model starts with: GPU layers, context length, KV cache type, batch sizes, MoE expert placement, speculative decoding, default sampling and more. `[default_preset]` applies to every model without its own preset; `[model_presets."<model id>"]` holds a model's own preset, saved by the preset studio, auto-tune, or by hand.

```toml
[default_preset]
context_length = 16384
kv_cache_k = "q8_0"
kv_cache_v = "q8_0"

[model_presets."qwen3-30b-a3b-Q4_K_M"]
context_length = 32768
ubatch_size = 2048
moe_offload = "first_n_layers"
moe_cpu_layers = 8
```

### Keep speech available while switching language models

Choose the speech model in Presets, enable **Always ready** and save. This sets both startup loading and pinning. Enif queues a load immediately when you enable both options for this model. It loads the model again on subsequent starts. Keep language models unpinned, leave GPU layers on automatic and request them by name. Enif loads pinned startup models first and protects them from swapping and idle expiry. An explicit unload still works. Enif always allows at least one on-demand slot alongside pins, subject to the memory budget. Both dashboards show the effective slot limit.

With VRAM scheduling enabled, Enif accounts for pinned allocations and can reduce automatic GPU layers for a dense model when enough system RAM is available. On CUDA hosts that expose GPU UUIDs without a device mask, it prefers the smallest available card that fits. Larger language models can still use the runtime's multi-GPU placement. Manual splits and custom arguments opt out of automatic card selection. These are estimates. Other processes and runtime buffers can affect the actual fit. The web server page shows the last 100 scheduling events since startup.

Two rules to know:

- **A model uses its own preset or the default, never a mix.** Enif looks up `model_presets` by the exact model id; if there is no entry, it uses `[default_preset]` as a whole.
- **Fields you leave out of a preset get the built-in defaults below, not the values from `[default_preset]`.** In the example, the Qwen preset runs with an `f16` KV cache, because `kv_cache_k` is not set in its own table. Repeat the settings you want in each model preset.

The full explanation of each field, with advice on when to change it, is in [Load presets](presets.md); MoE fields are covered in [MoE models](moe.md). Summary:

| Field | Type | Default | llama-server flag | Meaning |
|---|---|---|---|---|
| `gpu_layers` | integer | none (all layers) | `-ngl` | Layers on the GPU. Leave unset for all; `0` runs on the CPU. |
| `context_length` | integer | `8192` | `-c` | Context length in tokens. |
| `flash_attention` | bool | `true` | `-fa on` | Flash attention. |
| `kv_cache_k` | `"f16"`, `"q8_0"`, `"q4_0"` | `"f16"` | `--cache-type-k` | Data type of cached keys. |
| `kv_cache_v` | `"f16"`, `"q8_0"`, `"q4_0"` | `"f16"` | `--cache-type-v` | Data type of cached values. |
| `batch_size` | integer | `2048` | `-b` | Logical batch size for prompt processing. |
| `ubatch_size` | integer | `512` | `-ub` | Micro-batch: tokens processed per GPU step. Auto-tune varies this. |
| `threads` | integer | none (physical cores) | `-t` | CPU threads. |
| `mmap` | bool | `true` | `--mmap` / `--no-mmap` | Memory-map the model file. |
| `mlock` | bool | `false` | `--mlock` | Lock the model in RAM. |
| `rope_scaling` | `"none"`, `"linear"`, `"yarn"` | `"none"` | `--rope-scaling` | Context extension method; `none` uses the model's own. |
| `rope_freq_base` | float | none | `--rope-freq-base` | RoPE frequency base override. |
| `rope_freq_scale` | float | none | `--rope-freq-scale` | RoPE frequency scale override. |
| `split_mode` | `"layer"`, `"row"`, `"none"` | `"layer"` | `--split-mode` | How a model spreads over several GPUs. |
| `tensor_split` | string | none | `--tensor-split` | Share per GPU, for example `"1,1"` or `"60,40"`. |
| `embeddings` | bool | `false` | `--embeddings` | Enable the embeddings endpoint for this model. |
| `reranking` | bool | `false` | `--reranking` | Enable `/v1/rerank` and `/v1/reranking` for this model (auto-enabled for reranker GGUFs). |
| `cuda_device` | string | automatic | scheduler | Optional GPU UUID. Leave unset for automatic placement. An inherited CUDA device restriction takes precedence. |
| `keep_loaded` | bool | `false` | scheduler | Pin this model in VRAM so LRU eviction and idle TTL never unload it. |
| `load_on_startup` | bool | `false` | startup | Automatically load this model when Enif starts. |
| `whisper_language` | string | none (`auto`) | `-l` | Default ISO language code for `whisper-server` (`en`, `de`, `ja`, etc.). |
| `sd_offload_to_cpu` | bool | `false` | `--offload-to-cpu` | Keep Stable Diffusion text encoders in RAM between steps to save VRAM. |
| `sd_vae_tiling` | bool | `false` | `--vae-tiling` | Enable VAE tiling to lower peak VRAM at high image resolutions. |
| `sd_steps` | integer | none (model default) | `--steps` | Default denoising steps for `sd-server`. |
| `sd_cfg_scale` | float | none (model default) | `--cfg-scale` | Default guidance scale for `sd-server`. |
| `parallel_slots` | integer | none (llama.cpp decides) | `-np` | Requests the model serves at once. |
| `kv_unified` | bool | `false` | `--kv-unified` | One KV cache shared by all slots, so one request can use the whole context. |
| `speculative` | `"off"`, `"mtp"` | `"off"` | `--spec-type draft-mtp` | Speculative decoding with multi-token prediction. Runs one request at a time. |
| `spec_draft_max` | integer | none | `--spec-draft-n-max` | Tokens drafted per step. |
| `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repeat_penalty` | float (`top_k`: integer) | none | sampling flags | Default sampling; requests can override them. |
| `context_warning_above` | integer | none | - | Warn when the context is set above this length. |
| `cache_reuse` | integer | none (off) | `--cache-reuse` | Reuse cached prompt chunks of at least this many tokens after earlier text changed. |
| `prompt_cache_ram_mib` | integer | none (llama.cpp default) | `--cache-ram` | System RAM in MiB for saved prompt caches. |
| `moe_offload` | `"auto"`, `"off"`, `"all_cpu"`, `"first_n_layers"` | `"auto"` | `-cmoe` / `-ncmoe` | Where MoE expert weights live. Note the spelling differs from the CLI flag values. |
| `moe_cpu_layers` | integer | none | `-ncmoe N` | Layers whose experts stay in system RAM with `first_n_layers`. |
| `moe_cache_mib` | integer | none (sized automatically) | `--moe-cache-mib` | GPU memory for caching experts held in RAM; `0` turns it off. |
| `moe_cache_cpu_share` | float `0.0`-`1.0` | none (auto) | `--moe-cache-cpu-share` | Share of expert cache misses computed on the CPU. Auto picks `0.95` for small caches on discrete non-CUDA GPUs (Vulkan/ROCm), `0.0` on CUDA and Apple Silicon Metal. |
| `moe_direct_io` | `"auto"`, `"force_on"`, `"force_off"` | `"auto"` | `LLAMA_MOE_CACHE_DIRECT_IO` | Direct I/O streaming of experts from NVMe. |
| `moe_pin_mib` | integer | none (off) | `--moe-pin-mib` | GPU memory in MiB for permanently pinned hot MoE experts (Enif `llama.cpp` fork; ignored on official builds). |
| `moe_pin_warmup` | integer | none (`256`) | `--moe-pin-warmup` | Tokens observed before locking online-learned pinned experts when no saved profile exists yet. |
| `moe_expert_stats` | bool | `false` | `--moe-expert-stats` | Record per-layer MoE expert usage counts under `<data dir>/moe-stats/` (enabled automatically when `moe_pin_mib > 0`). |
| `rpc_servers` | list of strings | `[]` | `--rpc` | Private-network `host:port` addresses of `enif rpc-worker` nodes for splitting one model's VRAM across machines. Never expose RPC publicly. |
| `distributed_vram_mib` | integer | none (scale local VRAM) | planner | Optional total VRAM pool in MiB across all nodes for heterogeneous multi-pod `--rpc` or multi-Mac `mlx_distributed` setups; when unset, Enif scales local VRAM by the node count. |
| `mlx_kv_bits` | integer | none | `--kv-bits` | Apple Silicon MLX KV cache quantization bits, applied from the first token if the model supports it (note: enabling this disables continuous batching inside `mlx_lm.server`). |
| `mlx_cache_limit_mib` | integer | none | `mx.set_cache_limit` | Metal freed-buffer cache limit in MiB for `mlx_lm.server` so cached buffers do not crowd out other models. |
| `mlx_distributed` | table | none | `mlx.launch` | Multi-Mac MLX distributed config: `enabled` (`bool`), `backend` (`"auto"`, `"ring"`, `"jaccl"`, `"jaccl_ring"`, `"mpi"`), `strategy` (`"pipeline"`, `"tensor"`), `hosts` (list of IPs), and `hostfile` (optional path). |
| `extra_args` | list of strings | `[]` | appended verbatim | Extra `llama-server` arguments, for example `["--override-tensor", "exps=CPU"]`. Only admins may change them. |

## [[model_variants]]

A **variant** is a second configuration of one model file under its own id, for example a long-context or a CPU-expert version next to the default. It appears as its own model in `/v1/models`, routing presets and the scheduler, and has its own entry in `model_presets`. The web UI creates variants with the copy button on the Models page and copies the base model's preset at that moment.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `id` | string | required | Id clients and presets use. The web UI allows letters, digits and `- _ . / : +`, up to 120 characters. Must not equal an existing model id. |
| `model` | string | required | Id of the model file it is based on (not another variant). |
| `display_name` | string | the id | Name shown in the UI. |

```toml
[[model_variants]]
id = "qwen3-30b-a3b-Q4_K_M:long"
model = "qwen3-30b-a3b-Q4_K_M"
display_name = "Qwen3 30B A3B, 128k context"

[model_presets."qwen3-30b-a3b-Q4_K_M:long"]
context_length = 131072
kv_cache_k = "q8_0"
kv_cache_v = "q8_0"
rope_scaling = "yarn"
```

Variants of a model that is not found, and ids that clash with a real model, are skipped. A variant without its own `model_presets` entry uses `[default_preset]`. See [Models](models.md).

## [[providers]]

External model APIs that Enif can route requests to, next to your own GPUs. Clients call their models as `<provider name>/<model id>`. Full guide: [Providers and routing](providers-and-routing.md).

| Key | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | `""` | Unique name, used as the prefix in model names. The web UI allows letters, digits, `-`, `_` and `.`, up to 48 characters. |
| `kind` | `"open_ai"`, `"anthropic"`, `"gemini"` | `"open_ai"` | Wire protocol. `open_ai` covers any `/chat/completions` API (OpenAI, OpenRouter, DeepSeek, Groq, Mistral, Together, Ollama and others). |
| `base_url` | string | official address for `kind` | API base URL including the version path, for example `"https://openrouter.ai/api/v1"`. Empty or left out uses `"https://api.openai.com/v1"`, `"https://api.anthropic.com/v1"` or `"https://generativelanguage.googleapis.com/v1beta"` depending on `kind`. |
| `api_key` | string, **secret** | none | The provider's API key. |
| `enabled` | bool | `true` | With `false` the provider's models are not offered or used. |
| `models` | list of tables | `[]` | Models offered to clients (see below). |
| `headers` | table of strings | `{}` | Extra HTTP headers sent with every request, for example attribution headers some gateways want. |

A hand-written entry for OpenAI, Anthropic or Gemini itself can leave out `base_url`; set it for every other service (OpenRouter, Ollama, a self-hosted gateway).

Each entry in `models` (`[[providers.models]]`):

| Key | Type | Default | Meaning |
|---|---|---|---|
| `id` | string | `""` | The provider's model id, for example `"gpt-5.1"` or `"qwen/qwen3-coder"`. |
| `input_price_per_mtok` | float | none | US dollars per million input tokens, for cost statistics. |
| `output_price_per_mtok` | float | none | US dollars per million output tokens. |
| `cached_price_per_mtok` | float | input price | US dollars per million cached input tokens. |
| `context_length` | integer | none | Context length shown to clients. |

Listed models appear in `/v1/models` and get prices in the statistics. When `models` is not empty, only these models can be called: a request for `<provider>/<id>` with an unlisted id is not sent to the provider. When `models` is empty, any `<provider>/<id>` is passed through, unless a local model has exactly that name.

## [[presets]] (routing presets)

Despite the similar name, these are not load presets. A **routing preset** is a virtual model name: clients ask for it, and Enif picks a real target from an ordered fallback list, optionally depending on the request. Full guide: [Providers and routing](providers-and-routing.md).

| Key | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | `""` | Model name clients use, shown in `/v1/models`. Matched case-insensitively. The web UI allows letters, digits, `-`, `_` and `.`, up to 48 characters, and requires unique names. |
| `description` | string | `""` | Free text shown in the UI. |
| `aliases` | list of strings | `[]` | Other model names that land on this preset. `*` matches any text, case-insensitively: `"claude-*-haiku-*"`. Checked after exact preset names. |
| `targets` | list of strings | `[]` | Ordered fallback list: local model ids, cluster models, or `<provider>/<model>`. The first target that answers serves the request. The web UI requires at least one. |
| `settings` | table | `{}` | Optional request-time settings applied to routed calls: `reasoning_effort` (`"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`), `temperature` (`0..=2`), `top_p` (`0..=1`), `max_tokens` (`>= 1`), and `override_client` (`false` = default if unset, `true` = overwrite client values). |
| `rules` | list of tables | `[]` | Each rule requires `when` and every optional condition in `and` to match. Checked in order; the first matching rule uses its `targets` (or inherits the preset's `targets` when empty) and layers its `settings` on top of the preset's `settings`. |
| `enabled` | bool | `true` | With `false` the name and aliases are not resolved. |

Each rule has `when` (the condition) and `targets` (its own fallback list). The condition is a table with a `type` key:

| `when` | Matches when |
|---|---|
| `{ type = "long_context", min_tokens = 60000 }` | The prompt is estimated at `min_tokens` or more (about 4 characters per token). |
| `{ type = "tools" }` | The request offers tools (function calling). |
| `{ type = "images" }` | A message contains an image. |
| `{ type = "reasoning" }` (optional `effort`) | Without `effort`, matches any `reasoning_effort` other than `"none"` (OpenAI) or `thinking.type == "enabled"` (Anthropic). With `effort = "none" \| "minimal" \| "low" \| "medium" \| "high"`, matches that specific level. |

```toml
[[presets]]
name = "coder"
description = "Local coder, cloud for very long prompts"
aliases = ["claude-*-sonnet-*"]
targets = ["qwen3-coder-30b-a3b-Q4_K_M", "openrouter/qwen/qwen3-coder"]
rules = [
  { when = { type = "long_context", min_tokens = 60000 }, targets = ["openrouter/qwen/qwen3-coder"] },
  { when = { type = "images" }, targets = ["gemini/gemini-2.5-flash"] },
]
```

## [cluster]

Master mode: this server load-balances `/v1` requests across itself and other Enif servers (workers). Workers need no configuration for routing alone. Full guide: [Cluster](cluster.md).

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | bool | `false` | Route requests across the nodes below. |
| `accept_replicas` | bool | `false` | Allow Operator and Admin API keys to import model bundles. |
| `allow_worker_registration` | bool | `false` | Allow private-network workers to self-register via `POST /api/cluster/register` with an Operator or Admin key. |
| `serve_locally` | bool | `true` | Also run models on this server's own GPUs. With `false` the master only routes. |
| `nodes` | list of tables | `[]` | Worker servers (see below). |

Each `[[cluster.nodes]]` entry:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | `""` | Unique display name. The web UI allows letters, digits, `-`, `_` and `.`, up to 48 characters. |
| `url` | string | `""` | Base URL of the worker, for example `"http://gpu-server-2:1234"`. |
| `api_key` | string, **secret** | none | API key created on the worker with the `operator` scope (`enif apikey create cluster-master --scope operator`). |
| `replicate` | list of strings | `[]` | Base model IDs to copy when missing from this worker. |
| `enabled` | bool | `true` | With `false` the node is kept but not used. |

Use HTTPS or a private network between master and workers; the worker keys travel with every request.

## Environment variables

| Variable | Effect |
|---|---|
| `ENIF_HOME` | Directory for `config.toml` and all data instead of the per-user OS folders. |
| `ENIF_OIDC_CLIENT_SECRET` | Overrides `auth.oidc.client_secret`. An empty value is ignored. |
| `ENIF_SERVER_URL`, `ENIF_API_KEY` | Server address and API key for CLI control commands. See [CLI](cli.md#global-options). |
| `RUST_LOG` | Log filter. Default `enif=info,enif_server=info,enif_runtime=info,warn`. |
| `XDG_CONFIG_HOME`, `XDG_DATA_HOME` | Linux base folders for the default locations. |
| `ENIF_AUTO_RUNTIME` | Docker images only: llama.cpp backend to install on first start (`cuda`, `vulkan`, `rocm`, `cpu`) or `off`. |
| `ORT_DYLIB_PATH` | Fallback path to an ONNX Runtime shared library when neither `custom_onnx_runtime_path` nor a managed install is present. |
| `ENIF_HOST`, `PORT` | Override bind host and port for `enif serve` (used by container and RunPod modes). |
| `PORT_HEALTH`, `ENIF_HEALTH_PORT` | Companion port serving unauthenticated `GET /ping` readiness checks for serverless load balancers (`ENIF_HEALTH_PORT` takes precedence). |
| `ENIF_MODE` | Docker entrypoint mode: `serve` (default), `runpod-lb`, `runpod-serverless`, or `rpc-worker`. |
| `ENIF_INTERNAL_PORT` | Loopback port for `enif serve` in `runpod-serverless` mode (default `1234`). |
| `ENIF_SERVERLESS_CONCURRENCY` | Concurrent jobs per worker in `runpod-serverless` mode (default `1`). |
| `ENIF_RPC_HOST`, `ENIF_RPC_PORT`, `ENIF_RPC_MEM_MIB` | Bind address, port (default `50052`) and optional VRAM cap in MiB for `rpc-worker` mode in Docker. |
| `ENIF_RPC_SERVERS` | Comma-separated `host:port` list of RPC workers injected into the server's default preset at startup. |
| `ENIF_BOOTSTRAP_ADMIN_USER`, `ENIF_BOOTSTRAP_ADMIN_PASSWORD` | Create the initial admin account on first start when `auth.json` does not exist yet. |
| `ENIF_BOOTSTRAP_API_KEY` | Optional API key protecting `/v1` and authenticating serverless handlers on bootstrap. |
| `ENIF_BOOTSTRAP_MODELS` | Comma-separated models to download during container startup. |
| `ENIF_PRELOAD_MODEL` | Model ID to preload at startup before `GET /ping` switches from `204` to `200`. |
| `ENIF_CLUSTER_ENABLED`, `ENIF_CLUSTER_SERVE_LOCALLY`, `ENIF_CLUSTER_ALLOW_REGISTER` | Boolean overrides for `[cluster]` fields at startup. |
| `ENIF_CLUSTER_PEERS`, `ENIF_CLUSTER_MASTER_URL`, `ENIF_CLUSTER_API_KEY`, `ENIF_NODE_NAME`, `ENIF_ADVERTISE_URL`, `ENIF_INSTANT_CLUSTER_MODE` | Instant Cluster and worker self-registration settings (see [Cloud deployment](cloud-deployment.md)). |
| `ENIF_UPDATE_CHANNEL` | Desktop app only: update channel, `stable` or `beta` (default: the channel of the running version). |
| `ENIF_NO_UPDATE` | Desktop app only: set to any value to turn off update checks. |

There is no environment variable for `hf_token` in `enif serve` itself (though the Docker bootstrap entrypoint reads `HF_TOKEN`), provider keys, or per-node cluster keys in `config.toml`; store secrets in the file with `0600` permissions or in platform secret stores. See [Cloud deployment](cloud-deployment.md) for all container bootstrap combinations.

## Complete annotated example

A team server with accounts, single sign-on behind a reverse proxy, one external provider, a routing preset and one worker. Every value shown is valid; delete what you do not need, since every section is optional. Placeholders in angle brackets are not real values.

```toml
# ---------------------------------------------------------------------------
# Top-level settings: must come before the first [section].
# ---------------------------------------------------------------------------
models_dir = "/var/lib/enif/models"          # default: <data dir>/models
extra_model_dirs = ["/mnt/nvme/gguf"]        # more folders to scan
runtime_dir = "/var/lib/enif/runtime"        # default: <data dir>/runtime
# custom_llama_server_path = "/opt/llama.cpp/build/bin/llama-server"
runtime_channel = "official"                 # official | enif_fork
runtime_build = "b13171"                     # pin a llama.cpp build; remove for the newest
backend_preference = "auto"                  # auto | cuda | vulkan | rocm | metal | cpu
# hf_token = "<hugging face token>"          # SECRET: only for gated repositories

# ---------------------------------------------------------------------------
[server]
host = "127.0.0.1"           # only the local reverse proxy reaches Enif; use 0.0.0.0 without a proxy
port = 1234
cors_enabled = true          # CORS on /v1 for browser-based clients
# api_key = "<shared key>"   # SECRET: prefer `enif apikey create`
jit_load = true              # load models on request
idle_ttl_secs = 1800         # unload after 30 idle minutes; 0 = never
max_loaded_models = 2        # at most two models at once
vram_aware_scheduling = true # queue and swap instead of overfilling the GPUs
queue_timeout_secs = 300     # waiting requests fail with 503 after 5 minutes
max_queue_length = 128       # further requests get 429
auto_start_server = true     # desktop app only

# ---------------------------------------------------------------------------
[web]
enabled = true
public_url = "https://enif.example.com"     # address users open; needed for SSO behind a proxy
trust_proxy_headers = true                  # believe X-Forwarded-* from trusted_proxies
trusted_proxies = ["127.0.0.1", "::1"]
session_ttl_hours = 168

# ---------------------------------------------------------------------------
[auth]
local_login = true           # keep local accounts as a fallback to SSO
require_api_key = true       # /v1 always needs a key or a session

[auth.oidc]
enabled = true
display_name = "GitLab"
issuer_url = "https://gitlab.example.com"
client_id = "<application id>"
# client_secret: set ENIF_OIDC_CLIENT_SECRET instead of writing it here
scopes = ["openid", "profile", "email"]
username_claim = "preferred_username"
groups_claim = "groups"
allowed_groups = ["ml-team"]                # everyone else is refused
admin_groups = ["ml-team/admins"]
operator_groups = ["ml-team"]
auto_create_users = true
default_role = "viewer"

[auth.proxy]
enabled = false              # identity headers from a trusted proxy; see the table above

# ---------------------------------------------------------------------------
# Load presets. A model with its own entry uses only that entry; missing
# fields there take the built-in defaults, not the values below.
# ---------------------------------------------------------------------------
[default_preset]
context_length = 16384
flash_attention = true
kv_cache_k = "q8_0"
kv_cache_v = "q8_0"
batch_size = 2048
ubatch_size = 512

[model_presets."qwen3-coder-30b-a3b-Q4_K_M"]
context_length = 65536
flash_attention = true
kv_cache_k = "q8_0"
kv_cache_v = "q8_0"
ubatch_size = 2048
parallel_slots = 2
kv_unified = true
moe_offload = "first_n_layers"   # not "first-n" (that is the CLI spelling)
moe_cpu_layers = 6
temperature = 0.7
top_p = 0.8
top_k = 20
cache_reuse = 256

[model_presets."qwen3-coder-30b-a3b-Q4_K_M:long"]
context_length = 131072
kv_cache_k = "q8_0"
kv_cache_v = "q8_0"
rope_scaling = "yarn"
moe_offload = "all_cpu"

# A second configuration of the same file under its own id.
[[model_variants]]
id = "qwen3-coder-30b-a3b-Q4_K_M:long"
model = "qwen3-coder-30b-a3b-Q4_K_M"
display_name = "Qwen3 Coder 30B, 128k"

# ---------------------------------------------------------------------------
# External provider: clients use "openrouter/<model id>".
# ---------------------------------------------------------------------------
[[providers]]
name = "openrouter"
kind = "open_ai"
base_url = "https://openrouter.ai/api/v1"   # always set it explicitly
api_key = "<openrouter key>"                # SECRET
enabled = true
headers = { "X-Title" = "Enif" }

[[providers.models]]
id = "qwen/qwen3-coder"
input_price_per_mtok = 0.30
output_price_per_mtok = 1.20
context_length = 262144

# ---------------------------------------------------------------------------
# Routing preset: a virtual model name with fallbacks and rules.
# ---------------------------------------------------------------------------
[[presets]]
name = "coder"
description = "Local coder first, cloud for very long prompts"
aliases = ["claude-*-sonnet-*"]
targets = ["qwen3-coder-30b-a3b-Q4_K_M", "openrouter/qwen/qwen3-coder"]
enabled = true
rules = [
  { when = { type = "long_context", min_tokens = 60000 }, targets = ["qwen3-coder-30b-a3b-Q4_K_M:long", "openrouter/qwen/qwen3-coder"] },
]

# ---------------------------------------------------------------------------
# Cluster master with one worker.
# ---------------------------------------------------------------------------
[cluster]
enabled = true
serve_locally = true

[[cluster.nodes]]
name = "gpu-server-2"
url = "http://gpu-server-2:1234"
api_key = "<operator key created on gpu-server-2>"   # SECRET
enabled = true
```

After editing, start the server and check its first log lines for `Failed to read config`. The web UI's Settings page shows the values Enif actually loaded.
