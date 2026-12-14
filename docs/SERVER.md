# Running Enif as a server

Enif's headless `enif` binary contains everything a GPU server needs: the OpenAI-compatible API (`/v1`), the request scheduler, the llama.cpp process manager and a browser UI for managing all of it. This guide covers installation, first-run setup, sign-in (including GitLab and other OpenID Connect providers), reverse proxies, and connecting clients such as Open WebUI.

## Install

### One-line install (Linux)

```bash
# Whole machine: /opt/enif, dedicated `enif` user, systemd service on port 1234
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sudo sh -s -- --system

# Current user only (no root): ~/.local/lib/enif, run `enif serve` or `enif service install --user`
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sh
```

The installer picks the right archive for your CPU (x86_64 or aarch64), verifies it against `SHA256SUMS.txt`, and downloads the matching llama.cpp build for your GPU (CUDA for NVIDIA, Vulkan/ROCm for AMD, CPU otherwise). By default it installs only the server; on a desktop session it asks whether to add the desktop app (`--gui` / `--no-gui` skip the question).

| Option | Effect |
|---|---|
| `--system` | Machine-wide install with a systemd service (needs root) |
| `--host 0.0.0.0 --port 1234` | Address of the system service |
| `--gui` / `--no-gui` | Also install / never ask about the desktop app |
| `--no-service`, `--no-runtime` | Skip the service or the llama.cpp download |
| `--version v0.2.0` | Install a specific release |
| `update` / `uninstall [--purge]` | Update in place (restarts the service) / remove (keeps data unless `--purge`) |

The Enif binaries need glibc 2.35 or newer (Ubuntu 22.04+, Debian 12+, RHEL 10+). The host only needs GPU drivers; for NVIDIA that's the driver, with no CUDA toolkit required (the CUDA runtime libraries are installed next to `llama-server`).

The official llama.cpp builds that Enif downloads are built on newer Ubuntu releases and need a newer glibc (2.38+ at the time of writing), so on Debian 12 or Ubuntu 22.04 they do not start natively. Enif runs every newly installed build once (`llama-server --version`) and keeps the previous build active if it fails, with the reason. On such systems use the Docker image, or build llama.cpp yourself and set it as the custom `llama-server` path in Settings.

**Choosing the llama.cpp build:** llama.cpp publishes several builds a day. Pin one with `enif runtime install --build b13171` (or the build field on Hardware & Runtime); the pinned build is also used by the web UI's install button. Each build lives in its own folder; the previous one is kept, and `enif runtime rollback` (or **Roll back**) switches back to it.

### Docker

```bash
docker run -d --name enif --gpus all -p 1234:1234 -v enif-data:/var/lib/enif ghcr.io/rennerdo30/enif:cuda
```

`docker-compose.yml` in the repository is a ready-to-use example. Images: `:cuda` (NVIDIA, needs the NVIDIA Container Toolkit) and `:cpu` (amd64 and arm64). All state (config, accounts, models, runtime, logs) lives in the `/var/lib/enif` volume. On first start the container downloads the llama.cpp runtime into the volume; set `ENIF_AUTO_RUNTIME=off` to skip.

### Manual / other service managers

Unpack the `enif-<version>-linux-<arch>-server.tar.gz` archive anywhere and run:

```bash
ENIF_HOME=/srv/enif enif serve --host 0.0.0.0 --port 1234
```

`ENIF_HOME` keeps config, accounts, models, runtimes and logs in one directory; without it Enif uses the per-user OS directories. `enif service install [--user]` writes a systemd unit for you; on macOS, `enif service install` adds a launchd agent that starts Enif when you log in (logs in `~/Library/Logs/Enif`).

## First-run setup

Until the first account exists, only clients on the server itself can manage Enif, and nobody can sign in remotely. Create the admin account in one of three ways:

1. Open `http://127.0.0.1:1234/` on the server itself. A banner offers to create the admin account.
2. Open `http://<server>:1234/` from another machine and enter the **one-time setup token** printed at startup:
   `journalctl -u enif | grep -i "setup token"` (or `docker logs enif`).
3. On the server: `enif user add admin --role admin` (prints a generated password). For a system install, run it as the service user:
   `sudo -u enif ENIF_HOME=/var/lib/enif enif user add admin --role admin`.

## Roles and API keys

| Role | Can |
|---|---|
| Viewer | See models, telemetry, the request queue and logs |
| Operator | Everything a viewer can, plus load/unload models, downloads, presets and the playground |
| Admin | Everything, including settings, runtime installs, users and API keys |

API keys (Users & API keys page, or `enif apikey create`) authenticate machine clients with `Authorization: Bearer enif_…`:

- **Inference only**: just the `/v1` API. Use this for Open WebUI and other apps.
- **Viewer / Operator / Admin**: the management API, e.g. for the `enif` CLI against a remote server: `enif --server-url http://server:1234 --api-key enif_… ps`.

`/v1` stays open until you either enable **Require an API key for /v1** (Settings → API access) or create the first *Inference only* key. Management access always requires an account or a management key once the first account exists.

## Single sign-on with GitLab (or any OpenID Connect provider)

1. In GitLab, go to **Admin → Applications** (instance-wide) or **Group → Settings → Applications** and create an application:
   - **Redirect URI:** `https://enif.example.com/api/auth/oidc/callback` (shown in Enif under Settings → Sign-in methods)
   - **Confidential:** yes. **Scopes:** `openid`, `profile`, `email`
2. In Enif, under **Settings → Sign-in methods → Single sign-on**:
   - **Issuer URL:** your GitLab base URL, e.g. `https://gitlab.example.com`
   - **Client ID / Client secret:** from the GitLab application (or set `ENIF_OIDC_CLIENT_SECRET`)
   - **Groups claim:** `groups` (GitLab sends group paths such as `ml-team` or `ml-team/inference`)
   - Optional: **Allowed groups** (everyone else is refused), **Admin groups**, **Operator groups**, and the **Role for other users**
3. Set **Settings → Web access → Public URL** to the address users open (needed to build the redirect URI behind a proxy), then save.

Users signing in for the first time get an account automatically (disable **Create accounts on first sign-in** to pre-approve users instead). Group mappings are re-applied on every sign-in, so changing someone's GitLab groups changes their Enif role. Keycloak, Authentik, Microsoft Entra ID and Google work the same way with their issuer URLs.

The equivalent `config.toml` section:

```toml
[web]
public_url = "https://enif.example.com"

[auth.oidc]
enabled = true
display_name = "GitLab"
issuer_url = "https://gitlab.example.com"
client_id = "…"
# client_secret via ENIF_OIDC_CLIENT_SECRET
allowed_groups = ["ml-team"]
admin_groups = ["ml-team/admins"]
operator_groups = ["ml-team"]
```

## Behind a reverse proxy (HTTPS)

Enif speaks plain HTTP; put a reverse proxy in front for TLS. Example for Caddy:

```
enif.example.com {
    reverse_proxy 127.0.0.1:1234 {
        flush_interval -1   # stream tokens and live UI updates immediately
    }
}
```

nginx needs `proxy_buffering off;` for the same reason. Then in Enif:

- **Public URL** = `https://enif.example.com` (also turns on `Secure` cookies)
- **Trust X-Forwarded-For / -Proto** = on, with the proxy's address in **Trusted proxy addresses** (default `127.0.0.1, ::1`)

**Proxy authentication:** if the proxy already authenticates users (oauth2-proxy, Authelia, Authentik outpost), enable **Reverse proxy authentication** and Enif trusts the `X-Forwarded-User`, `X-Forwarded-Email` and `X-Forwarded-Groups` headers, but only from the trusted proxy addresses. Never expose Enif's port directly while this is on.

## Model scheduling and queueing

Enif loads models on demand when a request names one ("Load models on request"). When the requested model doesn't fit next to the loaded ones (by slot count, and with **VRAM-aware scheduling** by estimated GPU memory), the request **waits in a queue** instead of failing:

- The oldest waiting request decides the next swap, so no model starves.
- Idle models are unloaded first; busy models **finish their running requests** before they are unloaded.
- Every request already waiting for a model when it finishes loading is served in that load, so interleaved traffic for several models doesn't swap once per request.
- Concurrent requests for the same model share one load.
- A request that waits longer than **Queue timeout** gets `503` with `Retry-After`; when more than **Max queued requests** are waiting, new ones get `429`.

The Local Server page shows the live queue and which models are loading or finishing requests. On multi-GPU servers, the load preset's **Multi-GPU split** (layer/row, with optional proportions like `1,1,1`) controls how one model spreads across cards.

## Several GPU servers (cluster)

One Enif server can act as the **master** for others. Clients talk only to the master's `/v1`; the master sends each request to the server where it runs best. The other servers (**workers**) are ordinary Enif installs with their own models, GPUs and queue.

1. Install Enif on every GPU server and download the models each one should serve.
2. On each worker, create an API key with the **Operator** scope (**Users & API keys**, or `enif apikey create cluster-master --scope operator`).
3. On the master, open **Cluster**, choose **Add node**, enter the worker's address (e.g. `http://gpu-2:1234`) and key, and use **Test connection**.
4. Turn on **Load-balance across nodes**. Turn off **Also run models on this server** if the master only routes.

How a request is routed:

- A server that already has the model loaded wins, then one that is loading it, then one where it fits next to the loaded models, then one that has to swap.
- Running and queued requests count against a server, so traffic spreads out. When a model is busy (four or more running requests), a second copy is loaded on a server with free GPU memory instead of piling up.
- Model names are matched by id or display name; the worker gets its own model id.
- Follow-up turns of a conversation go back to the server that answered the earlier turns, as long as it still has the model loaded and isn't much busier than the others. That server's prompt cache already holds the conversation, so only the new turn has to be processed. A conversation is recognized by its model, tools, system prompt and first user message, and stays tied to its server for 15 minutes after the last turn.
- If a worker doesn't answer, the request goes to the next best server (up to two retries) and the worker is marked offline until its next health check (every 3 seconds).
- `/v1/models` on the master lists the models of all servers; the request log shows which node served each request.

Each worker still queues and swaps models for its own GPUs, so the rules in [Model scheduling and queueing](#model-scheduling-and-queueing) apply per server. Worker keys are stored in the master's `config.toml` and are never returned by the API. Use HTTPS or a private network between master and workers.

## Load presets, variants and speculative decoding

Each model has a load preset (Hardware & Runtime → Load preset studio). Beyond GPU layers, context and KV cache type it covers:

- **Parallel slots**: *Auto* leaves `-np` to llama.cpp, which then shares one KV cache between the slots so a single request can use the whole context. A fixed number splits the context between the slots unless **Shared KV cache** (`--kv-unified`) is on.
- **Speculative decoding (MTP)**: uses a multi-token-prediction draft (`mtp-*.gguf` next to the model or in an `MTP/` folder) or MTP heads inside the model file (`--spec-type draft-mtp`). It typically speeds up decoding by 30–70% and runs one request at a time. With MoE experts in system RAM, a rejected draft costs a pass over the slow experts, so Enif adapts it: with all experts in RAM (`-cmoe`) MTP stays off; with some in RAM (`-ncmoe`) drafts are limited to 2 tokens with at least 70% confidence (`--spec-draft-n-max 2 --spec-draft-p-min 0.7`), unless the preset sets a draft length. The Server page shows *MTP off* or *MTP limited* on the model when this happens.
- **Prompt cache**: llama.cpp keeps each conversation's processed prompt, so a follow-up turn only processes the new text, just like prompt caching at Anthropic or OpenAI. For hybrid and sliding-window models (Qwen3-Next, Gemma 3, gpt-oss and similar) Enif raises the cache checkpoints to 64 (`--ctx-checkpoints`), because their cache can only be restored from checkpoints and the default of 32 runs out in long agent sessions. **Reuse after edits** (`--cache-reuse N`, off by default; 256 is a good start) also reuses the cache when text earlier in the prompt changed. It has no effect on hybrid and sliding-window models. **RAM for saved prompts** (`--cache-ram`, default 8 GiB) sets how much system memory llama.cpp may use to keep conversations it had to move out of the GPU.
- **Default sampling** (temperature, top-p, top-k, min-p, presence and repeat penalty): the model vendor's recommended values; requests can still override them.
- **Context warning**: warns when the context is set above a length where a model or llama.cpp build is known to slow down or lose quality. Contexts beyond the model's trained length are always flagged.

**Auto-tune** (button in the preset studio, with a model selected) finds faster settings by measuring them. Enif loads the model several times. The saved preset runs first, then other micro-batch sizes. For mixture-of-experts models it also tries a few more and fewer expert layers in system RAM, and the expert cache switched on or off. Each time it measures prompt processing on a 4,096-token prompt and reply generation over 128 tokens (best of two runs, without prompt cache). The results table marks the best overall setting (the best combination of both speeds compared with the saved preset), the fastest replies and the fastest prompts, and **Apply** saves one as the model's preset. Settings that do not fit are listed as failed. A run takes about 5 to 15 minutes and needs an idle server. It stops as soon as other requests arrive, and afterwards the model is loaded or unloaded as it was before. The same is available on the command line:

```bash
enif tune qwen3-30b                # run and follow it live (Ctrl+C stops it)
enif tune qwen3-30b --apply best   # run, then save the best overall result
enif tune --status                 # show the current or last run
enif tune --apply 3                # save result 3 of the last run (or replies, prompts)
```

**Variants** are extra configurations of one model file under their own name, e.g. a long-context or CPU-expert version next to the default one. Create one with the copy button on the Models page; it starts with the model's settings, appears as its own model (in `/v1/models`, routing presets and the scheduler) and has its own preset.

Projectors (`mmproj*.gguf`) are found next to the model or in a parent folder up to the models folder, as in Hugging Face repositories that keep quantizations in subfolders.

**GPU memory planning** reads each model's tensor table: weights are exact (minus the input embeddings, which stay in host memory, and tensors pinned to the CPU with `--override-tensor …=CPU` in the extra arguments), the KV cache follows the model's real layout (hybrid recurrent layers, sliding-window layers, compressed MLA caches) and the projector and draft model are included. After a model has run once, Enif remembers how much memory it really used with that preset and plans with that.

## Local operations

`enif serve` writes a random admin token to `local-admin.token` in its data directory (readable only by the server's user). The `enif` CLI uses it automatically for commands against a server on the same machine, e.g. `enif ps` or `enif unload --all` inside the container or on the host, without creating an API key. The token is only accepted from loopback addresses.

## External providers and routing presets

**Providers** add model APIs next to your own GPUs. Open **Providers → Add provider**, pick a template (OpenAI, OpenRouter, Anthropic, Gemini, DeepSeek, Groq, Mistral, Together, Ollama) or enter any OpenAI-compatible address, paste the API key, choose **Load models** and tick the models to offer. Clients then call them as `<provider>/<model>`, e.g. `openrouter/meta-llama/llama-4-maverick`. Three API types are supported: OpenAI-compatible, the Anthropic Messages API and the Gemini API. Requests, responses and streams (tools, images, reasoning, token usage and prompt caching) are translated as needed. Keys are stored in `config.toml` and never returned by the API.

**Routing presets** are model names that Enif resolves itself. A preset has:

- **Targets**: an ordered fallback list of local models, cluster models or provider models. The first one that answers serves the request; unavailable models, unreachable providers, rate limits and server errors move on to the next.
- **Rules** (optional), checked in order: when the prompt is long (estimated tokens), the request uses tools, contains images or asks for reasoning, the rule's own targets are used.
- **Aliases** (optional): other model names, with `*` wildcards, that land on the preset. This lets clients with fixed model names use your routing, e.g. alias `claude-*-haiku-*` to a small local model.

Presets and provider models appear in `/v1/models`, and the Statistics page breaks requests down by preset, server and provider, with estimated cost where prices are known (OpenRouter reports them; set others in the provider's model list).

**Coding agents that speak the Anthropic API** (e.g. Claude Code) can use Enif directly: `/v1/messages` supports streaming, tools and images for every target. Point the agent at Enif and give it an Inference API key:

```bash
export ANTHROPIC_BASE_URL=http://<enif-host>:1234
export ANTHROPIC_AUTH_TOKEN=<enif inference key>
export ANTHROPIC_MODEL=coder        # a routing preset
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
```

The last line matters for speed. Without it, Claude Code puts a value at the start of the system prompt that changes with every request, so the local prompt cache never matches and every turn reprocesses the whole conversation. The Statistics page marks clients whose cache hit rate stays below 10%.

## Connecting Open WebUI and other clients

Open WebUI: **Admin Settings → Connections → OpenAI API → +**

- **API Base URL:** `http://<enif-host>:1234/v1`
- **API Key:** an Enif key with the *Inference only* scope (any value if `/v1` is open)

Every model in the Enif library appears in Open WebUI's model list; picking one loads it on demand, and parallel chats with different models are queued and swapped automatically. Any other OpenAI-compatible client (LangChain, the OpenAI SDKs, curl) works the same way.

## Files and logs

| Path (system install) | Contents |
|---|---|
| `/var/lib/enif/config.toml` | Settings (owner-only permissions; contains secrets you enter) |
| `/var/lib/enif/auth.json` | Accounts, API key hashes, sessions |
| `/var/lib/enif/models/`, `runtime/` | Downloaded models and llama.cpp builds |
| `/var/lib/enif/logs/` | Daily rotated logs (also in `journalctl -u enif`) |
| `/var/lib/enif/usage/` | Usage statistics, one JSON file of hourly totals per day (kept 90 days) |

Set `RUST_LOG=enif=debug,enif_server=debug,enif_runtime=debug` for verbose logs.
