# HTTP API reference

This page documents every HTTP route an Enif server exposes: the OpenAI- and Anthropic-compatible inference API under `/v1`, the control routes under `/enif` that the `enif` CLI uses, the management API under `/api` that the web UI uses, and the health check. Read it when you connect a client by hand, write automation against a server, or need to know exactly which role a call requires.

For connecting ready-made clients (Open WebUI, coding agents, SDKs), see [Clients](clients.md). For how accounts, keys and sign-in methods fit together, see [Security](security.md).

## Overview

All routes are served on one port (default `127.0.0.1:1234`, set by `server.host` and `server.port`; see [Configuration](configuration.md)).

| Prefix | Purpose | Who uses it | Auth |
|---|---|---|---|
| `/v1/*` | Inference: OpenAI chat, completions, embeddings, Responses shim, Anthropic Messages | Apps, SDKs, agents | API key when required (see [When /v1 needs a key](#when-v1-needs-a-key)) |
| `/enif/*` | Status, request log, load and unload | `enif` CLI, cluster masters | Viewer for `GET`, Operator for `POST` |
| `/api/*` | Full management: config, models, users, keys, cluster, providers, statistics, live events | Web UI, automation | Session cookie or management API key; role per route |
| `/health` | Liveness check | Load balancers, monitors | None |
| `/ping` | Readiness check (`204` loading, `200` ready, `503` failed; also served on `PORT_HEALTH` / `ENIF_HEALTH_PORT`) | Serverless load balancers | None |
| `/metrics` | Prometheus / OpenMetrics scrape endpoint (`text/plain; version=0.0.4`) | Monitoring (Prometheus, Grafana) | Viewer |
| everything else | The embedded web UI (single-page app) | Browsers | None for the static files |

The `/api` routes and the web UI are only mounted when `web.enabled` is `true` (the default). With the web UI turned off, `/api/*` answers `404`, which also breaks commands that use it, such as `enif tune`. `/v1`, `/enif` and `/health` are always available.

The examples on this page use these shell variables:

```bash
ENIF=http://gpu-server-1:1234
KEY=enif_0123456789abcdef...   # an API key created in the web UI or with `enif apikey create`
```

## Authentication

### Credentials Enif accepts

Enif checks the credentials of a request in this order and uses the first one present:

1. **API key** in `Authorization: Bearer <key>` (the prefix `bearer ` in lower case also works) or in `x-api-key: <key>`. If a key header is present, Enif uses only the key and ignores any session cookie. A key that does not match is an error (`401`) on the management routes and on a protected `/v1`; only an open `/v1` serves it like an anonymous request (see [When /v1 needs a key](#when-v1-needs-a-key)).
   - The **local admin token** is a special key; see [Local admin token](#local-admin-token).
   - The **legacy key** `server.api_key` from `config.toml` (or `enif serve --api-key`) is also accepted here.
2. **Session cookie** `enif_session`, set by the sign-in routes. Requests that change state also need the CSRF header; see [Browser sessions and CSRF](#browser-sessions-and-csrf).
3. **Reverse proxy identity** headers (by default `X-Forwarded-User`, `X-Forwarded-Email`, `X-Forwarded-Groups`), only when proxy authentication is enabled and the TCP peer is one of `web.trusted_proxies`.
4. **First-run loopback trust**: before the first account exists, a client connecting directly over loopback is treated as an admin. "Directly" means the peer address is loopback, the request carries no `X-Forwarded-For`, `Forwarded` or `X-Real-IP` header, and the `Host` header is `localhost` or a loopback IP (this blocks DNS-rebinding pages). Loopback trust is off when proxy authentication is enabled, and it never applies to `/v1`.

If none of these apply, the request is anonymous.

### Roles and key scopes

Roles are ordered: **viewer** < **operator** < **admin**. A route that needs operator also accepts admin.

| Role | Typical rights |
|---|---|
| `viewer` | Read state, models, logs, statistics, cluster, providers, presets, tune status |
| `operator` | Viewer plus load/unload, downloads, load presets, auto-tune, clearing the request log, inference, and model imports with a named key on an opted-in worker |
| `admin` | Everything: configuration, runtime installs, users, API keys, providers, routing presets, variants, cluster nodes |

API keys carry a **scope**. The scope decides what the key may do:

| Scope | `/v1` inference | `/enif` and `/api` |
|---|---|---|
| `inference` | Yes | No (`403` on every management route) |
| `viewer` | **No** on a protected `/v1` (`403 This API key may not run inference`); an open `/v1` serves everyone | Viewer |
| `operator` | Yes | Operator |
| `admin` | Yes | Admin |

Other credentials map like this:

| Credential | Management role | May run inference |
|---|---|---|
| Session or proxy identity of an account | The account's role | Operator and admin accounts only |
| Legacy `server.api_key` | Operator | Yes |
| Local admin token (from loopback) | Admin | Yes |
| First-run loopback trust | Admin | Not applicable (never used for `/v1`) |

A key created by a user never grants more than that user's **current** role: an `admin`-scope key created by someone who was later demoted to operator acts as operator. When the creating user is disabled, their keys stop working; when the user is deleted, their keys are deleted with them. Keys created with the `enif apikey` command have no creator and keep their scope. Keys can have an expiry date; expired keys are rejected.

Keys are shown once when created (they start with `enif_`). Enif stores only a SHA-256 hash.

### When /v1 needs a key

`/v1` requires credentials as soon as any of these is true:

- `auth.require_api_key = true` (Settings, **Require an API key for /v1**),
- a legacy `server.api_key` is set,
- at least one API key with the `inference` scope exists.

Creating `viewer`, `operator` or `admin` keys does not close `/v1` by itself.

While `/v1` is open:

- Requests **without** credentials are accepted and counted under the client's IP address in the statistics.
- Requests with an **unknown, revoked or expired key** (for example a placeholder such as `sk-none` that a client insists on sending) are served like anonymous requests and counted under the client's IP address.
- **Viewer** keys and signed-in browser sessions of viewer accounts are served too, counted under the key name (`key:<name>`) or the account name.

Once `/v1` is protected, an unknown key gets `401 Invalid or missing API key` and a viewer key or viewer session gets `403 This API key may not run inference`.

`GET /enif/status` reports the current state as `auth_enabled`, and `GET /api/config` as `inference_auth_required`.

### Browser sessions and CSRF

`POST /api/auth/login`, `POST /api/auth/setup`, `POST /api/auth/password` and the single sign-on callback set the session cookie:

```text
enif_session=<token>; Path=/; HttpOnly; SameSite=Lax; Max-Age=<session_ttl_hours * 3600>[; Secure]
```

`Secure` is added when the request came over HTTPS (a trusted proxy sent `X-Forwarded-Proto: https`) or `web.public_url` starts with `https://`. Sessions last `web.session_ttl_hours` (default 168 hours, one week).

Every sign-in response contains a `csrf_token`. With a session cookie, every request other than `GET`, `HEAD` and `OPTIONS` must send it back in the `X-CSRF-Token` header, otherwise it fails with `403 Missing or invalid CSRF token`. API-key requests do not need it.

For callers without a cookie (loopback trust and proxy identities), Enif instead rejects state-changing requests whose `Origin` header names a different site than the `Host` header or `web.public_url`.

A session from curl, for testing:

```bash
# Sign in and keep the cookie
curl -s -c jar.txt -H 'content-type: application/json' \
  -d '{"username":"admin","password":"a-long-password"}' \
  $ENIF/api/auth/login | tee me.json
CSRF=$(jq -r .csrf_token me.json)

# Reads need only the cookie
curl -s -b jar.txt $ENIF/api/state | jq .snapshot.version

# Writes also need the CSRF header
curl -s -b jar.txt -H "X-CSRF-Token: $CSRF" -H 'content-type: application/json' \
  -d '{"model_id":"qwen3-30b-a3b"}' $ENIF/api/models/load
```

For automation, prefer an API key: `curl -H "Authorization: Bearer $KEY" ...`.

### Local admin token

When the server starts, it writes a random token to `local-admin.token` in its data directory (owner-only permissions on Unix). The token acts as an admin key, but only from loopback addresses: copied to another machine it is useless. The `enif` CLI reads it automatically when it talks to a server on `localhost` or a loopback IP, so `enif ps` or `enif unload --all` work on the server itself without creating a key. Requests made with it are logged as `local-admin`.

```bash
curl -H "Authorization: Bearer $(cat /var/lib/enif/local-admin.token)" http://127.0.0.1:1234/enif/status
```

### First-run setup

Until the first account exists:

- Direct loopback clients have admin access to `/enif` and `/api` (see above).
- `GET /api/auth/status` returns `"setup_required": true`, and `"setup_requires_token": true` when the caller is not a direct loopback client.
- `POST /api/auth/setup` creates the first admin. From loopback it needs only a username and password. From elsewhere it also needs the one-time **setup token**, which `enif serve` prints at startup and writes to the log (`First-run setup token: ...`).

```bash
curl -s -c jar.txt -H 'content-type: application/json' \
  -d '{"username":"admin","password":"a-long-password","token":"<setup token>"}' \
  $ENIF/api/auth/setup
```

Creating the first account ends loopback trust and invalidates the setup token. Alternatively, run `enif user add admin --role admin` on the server (see [CLI](cli.md)). Usernames are 1 to 64 characters of letters, digits, `.`, `_`, `-` and `@`; passwords need at least 8 characters.

Failed sign-ins and failed setup-token attempts are rate limited: after 10 attempts from one address within 15 minutes, further attempts get `429` until the window passes. A successful sign-in resets the counter.

## Inference API (`/v1`)

Enif's canonical format is the OpenAI chat format. A request arrives as OpenAI or Anthropic, Enif resolves the model name to one or more **targets** (a model on this server, a cluster worker, or an external provider), sends it to the first target that answers, and translates the answer back to the client's format. When client and target speak the same protocol, the body and stream pass through byte for byte.

| Method | Path | Format |
|---|---|---|
| `GET` | `/v1/models` | OpenAI model list |
| `POST` | `/v1/chat/completions` | OpenAI chat completions, streaming and non-streaming |
| `POST` | `/v1/completions` | OpenAI legacy text completions |
| `POST` | `/v1/embeddings` | OpenAI embeddings |
| `POST` | `/v1/rerank` | Reranking (also `/v1/reranking`; llama.cpp `--reranking`, Cohere/Jina-compatible JSON) |
| `POST` | `/v1/audio/transcriptions` | OpenAI speech-to-text (`multipart/form-data`, routed to local `whisper-server`, managed ONNX Runtime **Parakeet-TDT**, or OpenAI-compatible provider) |
| `POST` | `/v1/audio/translations` | OpenAI audio translation to English (`multipart/form-data`, `whisper-server`, ONNX Runtime, or OpenAI-compatible provider) |
| `POST` | `/v1/audio/speech` | OpenAI text-to-speech (JSON in, audio file out; `llama.cpp` TTS model, managed ONNX Runtime **Kokoro-82M** / **tiny-voca**, or OpenAI-compatible provider) |
| `GET` | `/v1/realtime` | OpenAI Realtime voice sessions (WebSocket) with **Silero neural VAD v6.3** (RMS fallback), STT, chat hand-off and TTS |
| `POST` | `/v1/images/generations` | OpenAI image generation (JSON, routed to local `sd-server` or OpenAI-compatible provider) |
| `POST` | `/v1/images/edits` | OpenAI image editing (`multipart/form-data`, `sd-server` or OpenAI-compatible provider) |
| `POST` | `/v1/responses` | OpenAI Responses API (streaming SSE and non-streaming, `previous_response_id` chaining, `store`, rich multimodal/JSON schema mapping) |
| `GET` | `/v1/responses/{id}` | Fetch a stored response scoped to the calling client (`404` if missing, expired, or owned by another client) |
| `DELETE` | `/v1/responses/{id}` | Delete a stored response scoped to the calling client |
| `POST` | `/v1/messages` | Anthropic Messages, streaming and non-streaming |
| `POST` | `/v1/messages/count_tokens` | Anthropic token count (estimate) |

All `/v1` routes need a JSON body with `Content-Type: application/json` (for `POST`). Malformed JSON is rejected by the HTTP framework with a plain-text `400`/`422` (or `415` without the content type) before Enif sees it.

### Model names

The `model` field decides where a request goes. Enif resolves it in this order:

1. **Routing preset by name** (case-insensitive), for example `coder`. The preset's rules are checked in order (long prompt, tools, images, reasoning); the first matching rule's targets are used, otherwise the preset's default targets. See [Providers and routing](providers-and-routing.md).
2. **Routing preset by alias**: aliases are glob patterns with `*` (case-insensitive), for example `claude-*-haiku-*`. This lets clients with hard-coded model names land on your preset.
3. Otherwise the name itself is the only target.

Each target is then resolved:

- **`<provider>/<model>`**: if the part before the first `/` is the name of an enabled provider (case-insensitive), the request goes to that provider with the rest as the model id, for example `openrouter/meta-llama/llama-4-maverick`. If the provider has a model list, only listed models (exact id) go to it; a name with an unlisted model is not a provider model and is looked up locally instead, which usually ends in `404`. A provider with no models listed passes any model through. Listed models also carry prices and appear in `/v1/models`. If a local model has exactly this id and the provider does not list it, the local model wins (Hugging Face style ids like `org/model` stay local).
- **Cluster** (when cluster mode is on, and the name is not empty or `default`): Enif picks the best server among online workers that offer the model and, if **serve locally** is on, this server. Workers match on the exact id, or case-insensitively on the id or display name. See [Cluster](cluster.md).
- **This server**:
  - An empty name or `default` uses the most recently used ready local model for the requested task (`503` if none qualifies). A prediction or idle check alone cannot make a model the default.
  - A loaded model whose id or display name matches (case-insensitive) is used directly.
  - Otherwise Enif searches the model library: exact id, then id ignoring case, then display name ignoring case, then a **unique partial name**: a piece of the id that only one model contains (`gemma` finds `gemma-4-26b` if no other model id contains `gemma`). An ambiguous partial name finds nothing, so a typo cannot silently pick another model.
  - **Variants** (extra configurations of one model file, see [Load presets](presets.md)) are ordinary library entries with their own id.
  - If the model is not loaded, it is loaded on demand when **load on request** (`server.jit_load`, default on) is enabled; the request waits in the model-swap queue meanwhile. See [Scheduling](scheduling.md).

### GET /v1/models

Lists what clients can ask for, in this order:

| `enif_state` | Entries |
|---|---|
| `loaded` | Models currently loaded and ready on this server |
| `available_jit` | The rest of the local library (only when load on request is on) |
| `cluster` | Models offered by online cluster workers and not already listed; `enif_nodes` names the workers |
| `preset` | Enabled routing presets; `enif_targets` lists their default targets |
| `provider` | Models listed for enabled providers, as `<provider>/<model>`; `owned_by` is the provider name |

```bash
curl -s -H "Authorization: Bearer $KEY" $ENIF/v1/models
```

```json
{
  "object": "list",
  "data": [
    { "id": "qwen3-30b-a3b", "object": "model", "created": 1765700000, "owned_by": "enif", "enif_state": "loaded" },
    { "id": "gemma-4-26b", "object": "model", "created": 1765000000, "owned_by": "enif", "enif_state": "available_jit" },
    { "id": "coder", "object": "model", "created": 0, "owned_by": "enif", "enif_state": "preset",
      "enif_targets": ["qwen3-30b-a3b", "openrouter/qwen/qwen3-coder"] },
    { "id": "openrouter/qwen/qwen3-coder", "object": "model", "created": 0, "owned_by": "openrouter", "enif_state": "provider" }
  ]
}
```

Preset aliases are not listed.

### POST /v1/chat/completions

```bash
curl -s -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{
        "model": "qwen3-30b-a3b",
        "messages": [{"role": "user", "content": "Summarize RAID 5 in one sentence."}],
        "temperature": 0.7
      }' \
  $ENIF/v1/chat/completions
```

**Which fields reach the model.** For a model on this server, a cluster worker or an OpenAI-compatible provider, Enif forwards your request body unchanged except for two things: `model` is replaced by the resolved id, and for streaming chat requests `stream_options: {"include_usage": true}` is added if you did not set `stream_options`. Every other field passes through, including llama.cpp extensions such as `top_k`, `min_p`, `repeat_penalty`, `grammar` or `json_schema`. Sampling values you send override the defaults saved in the model's load preset.

For Anthropic and Gemini providers the request is translated, and only fields with an equivalent survive:

| OpenAI field | Anthropic provider | Gemini provider |
|---|---|---|
| `messages` (system/developer, user text and images, assistant text and tool calls, tool results) | `system`, `messages` content blocks | `systemInstruction`, `contents` parts |
| `max_completion_tokens` / `max_tokens` | `max_tokens` (default 4096; Anthropic requires one) | `maxOutputTokens` |
| `temperature`, `top_p` | Same (dropped when reasoning is on) | `temperature`, `topP` |
| `seed` | Dropped | `seed` |
| `stop` | `stop_sequences` | `stopSequences` |
| `tools`, `tool_choice` | `tools`, `tool_choice` | Function declarations |
| `reasoning_effort` (`low`/`minimal`, `medium`, `high`) | `thinking` budget 1,024 / 4,096 / 16,384 tokens | `thinkingConfig` budget 1,024 / 8,192 / 24,576 tokens |
| `response_format` (`json_object`, `json_schema`) | Dropped | `responseMimeType`, `responseJsonSchema` |
| `user` | `metadata.user_id` | Dropped |

Anthropic and Gemini providers only accept chat requests; `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/audio/*` and `/v1/images/*` sent to them fail over to the next target.

**The response.** When the target speaks OpenAI, you receive its response body unchanged. For llama.cpp models this includes llama.cpp's `timings` object next to `usage`. Answers from Anthropic or Gemini providers are translated into a `chat.completion` with `message.content`, `message.tool_calls`, `message.reasoning_content` (thinking) and `usage`; their `model` field is the name you asked for.

### Streaming

Set `"stream": true`. The response is `text/event-stream` with `Cache-Control: no-cache`:

- OpenAI clients receive `data: {chat.completion.chunk}` lines and a final `data: [DONE]`. Because Enif adds `include_usage` to chat streams, the last chunk before `[DONE]` usually has `"choices": []` and a `usage` object. Streams from Anthropic and Gemini providers are translated into the same chunk format.
- The model slot stays reserved until the stream ends, so Enif never unloads a model in the middle of an answer.
- If you disconnect, Enif stops reading from the backend and logs the request as `Client disconnected`.

Behind a reverse proxy, turn off response buffering (`proxy_buffering off;` in nginx, `flush_interval -1` in Caddy) or tokens arrive in bursts. See [Operations](operations.md).

### Usage, timings and the request log

Enif reads token counts and speeds from each answer to fill the request log and the statistics:

| Source | Fields Enif reads |
|---|---|
| OpenAI `usage` | `prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`, `cache_creation_input_tokens` |
| llama.cpp `timings` | `cache_n` (prompt tokens reused from the KV cache, the memory of already processed text), `prompt_n`, `predicted_n`, `prompt_per_second` (prefill speed), `predicted_per_second` (generation speed) |
| Anthropic `usage` | `input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens` |

When an answer reports no usage, Enif counts streamed content chunks as an approximation of the completion tokens and computes tokens per second from the elapsed time. Cost is estimated only for provider models with prices (`input_price_per_mtok`, `output_price_per_mtok`, `cached_price_per_mtok`, in US dollars per million tokens).

Every `/v1` request (except `count_tokens` and `GET /v1/models`) becomes a request log entry; see [`GET /enif/logs`](#get-eniflogs).

### POST /v1/completions

Legacy text completion with `prompt`. Routed like chat; the body passes through to OpenAI-protocol targets unchanged (no `stream_options` is added). Anthropic and Gemini providers do not support it.

```bash
curl -s -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model":"qwen3-30b-a3b","prompt":"def fibonacci(n):","max_tokens":64}' \
  $ENIF/v1/completions
```

### POST /v1/embeddings

Routed like chat and passed through unchanged. Enif starts `llama-server` with `--embeddings` (and raises `-ub` to at least `-b` so non-causal encoder inputs fit) when the GGUF file is an embedding model or the model's load preset has **Embeddings** turned on; other models reject embedding requests.

```bash
curl -s -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model":"bge-m3","input":["first text","second text"]}' \
  $ENIF/v1/embeddings
```

### POST /v1/rerank

Also available at `/v1/reranking`. Routed like embeddings and passed through unchanged. Enif starts `llama-server` with `--reranking` (and `-ub >= -b`) automatically for reranker GGUFs (`pooling_type = rank` or `rerank` in the model name) or when **Reranking** is turned on in the model's load preset.

```bash
curl -s -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model":"bge-reranker-v2-m3","query":"local inference","documents":["first doc","second doc"],"top_n":2}' \
  $ENIF/v1/rerank
```

### POST /v1/audio/speech

Text-to-speech. The request is the OpenAI Speech API JSON (`model`, `input`, `voice`, `response_format`, `speed`); the response is the audio file with its own `Content-Type` (`audio/wav` from local models). Routing, presets and fallback work as for the other endpoints; Anthropic and Gemini targets fail over to the next target.

A local target must be a [text-to-speech model](models.md#text-to-speech-models). For it, Enif adapts the request to what `llama-server` accepts, so OpenAI clients work without extra settings:

| Field | What Enif does for a local model |
|---|---|
| `voice` | Kept when the model ships a voice of that name (listed in its `llama-server` `GET /props`, for example `Liesel_de_F_1`). Any other name, such as OpenAI's `alloy`, is replaced by the model's voice for the text's language, preferring the gender of the model's default voice; without one, the model's default voice speaks. Models without predefined voices (voice cloning models) always use their default. |
| `lang` | When missing, detected from `input`: Japanese (kana), Korean (Hangul), Chinese (Han characters), German (umlauts or common German words), otherwise English. Only sent to models whose `llama-server` pipeline uses it (Qwen3-TTS, ZONOS3, LFM3-Audio). Set it yourself for other languages. |
| `response_format` | `wav` (default) and `pcm` pass through. Other formats, including OpenAI's default `mp3`, are answered with WAV. |
| `stream_format` | Removed: Enif returns complete files. |

**ONNX speech models** (the [managed ONNX Runtime engine](models.md#onnx-speech--audio-models-managed-onnx-runtime)) map voices themselves: a voice of the model (`F2`, `M2`, `M2-standard`, `af_heart`, `bf_emma`, `ef_dora`, `ff_siwis`, `if_sara`, `pf_dora`, ...) is used as sent, an OpenAI voice name picks a matching voice, anything else the model's default. `speed` (0.5 to 2.0) changes the speaking rate, and models with an accent control accept `accent` (0 = standard German, 1 = Austrian, up to 1.6). Input is limited to 20,000 characters.

**Audio formats and streaming.** For local TTS backends (`llama-server` and managed ONNX Runtime), Enif accepts `response_format` values `wav`, `pcm`, `flac`, `mp3`, `opus`, and `aac`. `flac`, `mp3`, and `opus` (Ogg Opus) are encoded in pure Rust; `aac` uses `ffmpeg` when available on `PATH` and falls back cleanly to `audio/wav` otherwise. Setting `stream_format` to `"sse"` emits OpenAI `speech.audio.delta` (base64 audio) and `speech.audio.done` events; `"audio"` streams sentence-by-sentence chunks from ONNX Runtime directly.

Other `llama-server` TTS options (`seed`, `speaker_ref_b64`, `speaker_ref_text`, `loudness`, ...) pass through unchanged; see llama.cpp's server documentation. Requests to providers and other Enif nodes are forwarded as sent. The request log shows the text as the request and the length of the returned WAV as audio seconds.

```bash
curl -s -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model":"ZONOS3-Mini-Q8_0","input":"Guten Morgen! Wie kann ich helfen?","voice":"alloy"}' \
  -o speech.wav $ENIF/v1/audio/speech
```

An empty `input` returns `400 invalid_request_error`. A model that is not a text-to-speech model returns `400 incompatible_model`.

### GET /v1/realtime (WebSocket)

Voice sessions in the format of OpenAI's Realtime API, for voice clients such as [Open WebUI's Realtime call mode](clients.md#realtime-voice-calls). Connect with `GET /v1/realtime?model=<text-to-speech model>` and the usual `Authorization` header. Enif has no speech-to-speech model; it builds the voice model from models it serves:

1. **Listening.** Audio arrives as `input_audio_buffer.append` (base64 PCM16 mono, 24 kHz). Server voice activity detection uses **Silero neural VAD v6.3** (auto-fetched with ONNX Runtime; falls back automatically to the adaptive RMS energy gate when unavailable) and sends `input_audio_buffer.speech_started`, `speech_stopped` and `committed`. `audio.input.turn_detection` in `session.update` sets `threshold`, `silence_duration_ms` (default 500) and `prefix_padding_ms` (default 300); `null` turns detection off, then `input_audio_buffer.commit` ends a turn. Turns end after 30 s at the latest.
2. **Transcription.** Each turn is resampled to 16 kHz and sent to `/v1/audio/transcriptions` with the session's `audio.input.transcription.model` (and `language`). Enif answers with `conversation.item.input_audio_transcription.completed` (or `.failed`). A turn with less than 250 ms of speech gets an empty transcript and is not transcribed.
3. **Answering.** Enif does not reply on its own. On `response.create` whose `metadata.input_item_id` names a transcribed turn, it calls the client's `generate_chat_completion` tool with `{"request": "<transcript>"}`, so the client's chat model answers. When the session has no such tool, the response is empty.
4. **Speaking.** On `response.create` whose `metadata.call_id` names a `function_call_output` with `{"status": "completed", "answer": "..."}`, Enif removes Markdown (code blocks, links, emphasis, tables), splits the answer into sentences and speaks them one by one through `/v1/audio/speech` with the URL's model and the session's `audio.output.voice`. Each sentence arrives as `response.output_audio_transcript.delta` and `response.output_audio.delta` events (PCM16, 24 kHz). `response.cancel` stops after the current sentence.

Other responses (status updates, gestures, failed tool calls) complete without output. `conversation.item.create`, `.delete` and `.truncate` are acknowledged; `session.update` returns `session.updated`. Instructions are stored but not used. Transcription and speech requests appear in the request log and statistics like any other request, under the connecting client.

### POST /v1/messages (Anthropic Messages API)

Anthropic clients and coding agents can talk to Enif directly, for any target: local models, cluster workers and every provider type. Streaming, tools, images and thinking are supported. The key can be sent as `x-api-key` (what Anthropic SDKs send) or as `Authorization: Bearer`. The `anthropic-version` header is accepted but not required.

```bash
curl -s -H "x-api-key: $KEY" -H 'content-type: application/json' \
  -d '{
        "model": "coder",
        "max_tokens": 1024,
        "system": "You are a terse assistant.",
        "messages": [{"role": "user", "content": "Name three sorting algorithms."}]
      }' \
  $ENIF/v1/messages
```

When the target is an **Anthropic provider**, the request body is forwarded unchanged (only `model` is replaced) and the answer passes through. For every other target Enif translates the request to OpenAI chat format, which keeps:

- `system` (a string or text blocks),
- message content: `text`, `image` (base64 or URL source), `tool_use`, `tool_result` (with `is_error: true` the result text is prefixed with `Error: `), and `thinking` blocks in earlier assistant turns (sent as `reasoning_content`),
- `max_tokens`, `temperature`, `top_p`, `stop_sequences`, `stream`,
- `tools` (those with an `input_schema`) and `tool_choice` (`auto`, `any`, `none`, `tool`),
- `thinking` with `type: "enabled"`: the budget becomes `reasoning_effort` (`low` up to 1,024 tokens, `medium` up to 4,096, `high` above; 4,096 when no budget is given),
- `metadata.user_id` as `user`.

Other fields, such as `top_k` or `cache_control`, are dropped for non-Anthropic targets.

Non-streaming answers are returned as an Anthropic `message` with `thinking` (with an empty `signature`), `text` and `tool_use` content blocks. `stop_reason` maps from the OpenAI finish reason: `length` becomes `max_tokens`, `tool_calls` becomes `tool_use`, `content_filter` becomes `refusal`, anything else `end_turn`. Usage is reported as `input_tokens` (prompt tokens minus cached ones), `output_tokens` and `cache_read_input_tokens`.

Streaming answers use the Anthropic event sequence: `message_start`, then per content block `content_block_start`, `content_block_delta` (`thinking_delta`, `text_delta` or `input_json_delta`) and `content_block_stop`, then `message_delta` (with `stop_reason` and usage) and `message_stop`. An upstream error mid-stream is sent as an `error` event.

### POST /v1/messages/count_tokens

Returns a fast estimate, not a real tokenizer count: the characters of all message contents, tool calls and tool definitions divided by four. Agents use it to decide when to compact their context. It does not contact any model and is not logged.

```bash
curl -s -H "x-api-key: $KEY" -H 'content-type: application/json' \
  -d '{"model":"coder","messages":[{"role":"user","content":"Hello there"}]}' \
  $ENIF/v1/messages/count_tokens
```

```json
{ "input_tokens": 2 }
```

### POST /v1/responses (streaming & stateful Responses API)

Maps the OpenAI Responses API onto Enif's canonical chat pipeline with both non-streaming JSON and SSE streaming (`"stream": true`):

| Field | Mapped to |
|---|---|
| `model` | `model` (resolved like any other request) |
| `instructions` | A system message |
| `input` as a string | One user message |
| `input` as an array of items | Messages (`developer`/`system`/`user`/`assistant`/`tool`), content parts (`input_text`, `output_text`, `input_image`), `function_call` and `function_call_output` |
| `temperature`, `top_p` | `temperature`, `top_p` |
| `max_output_tokens` | `max_tokens` |
| `text.format` | `response_format` (`json_object` / `json_schema`) |
| `tools`, `tool_choice` | OpenAI chat `tools` / `tool_choice` (accepts flat function names) |
| `reasoning.effort` / `reasoning_effort` | `reasoning_effort` |
| `previous_response_id` | Prepends stored turn history from the caller's own previous response (`404` if missing, expired, or owned by another client) |
| `store` | Default `true`; stores up to 512 responses in memory with a 60-minute TTL and LRU eviction, scoped strictly per client. Set `false` to skip persistence |
| `stream` | Emits Responses API SSE events (`response.created`, `response.in_progress`, `response.output_item.added`, `response.content_part.added`, `response.output_text.delta`, `response.output_text.done`, `response.content_part.done`, `response.function_call_arguments.delta`, `response.function_call_arguments.done`, `response.reasoning_text.delta`, `response.output_item.done`, `response.completed`, or `response.failed`) with UTF-8-safe byte-buffered decoding |

Stored responses can be inspected and removed with `GET /v1/responses/{id}` and `DELETE /v1/responses/{id}` (scoped to the calling client; `404` otherwise). Errors use the chat-completions error format (or `response.failed` once an SSE stream has started).

```bash
curl -s -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model":"qwen3-30b-a3b","instructions":"Answer briefly.","input":"What is a GGUF file?"}' \
  $ENIF/v1/responses
```

```json
{
  "id": "resp_5f0c...",
  "object": "response",
  "created_at": 1765700000,
  "status": "completed",
  "model": "qwen3-30b-a3b",
  "output": [{ "type": "message", "role": "assistant",
               "content": [{ "type": "output_text", "text": "A single-file format for quantized models..." }] }],
  "output_text": "A single-file format for quantized models...",
  "usage": { "input_tokens": 24, "output_tokens": 17, "total_tokens": 41 }
}
```

### Gemini

Enif does not offer a Gemini-format endpoint for clients. Gemini is supported as an **upstream provider**: OpenAI and Anthropic clients can call Gemini models as `<provider>/<model>` (for example `gemini/gemini-2.5-flash`) or through a routing preset, and Enif translates requests, answers and streams (`streamGenerateContent?alt=sse`). See [Providers and routing](providers-and-routing.md).

### Fallback between targets

A routing preset lists several targets. Enif tries them in order and moves on when a target:

- cannot be reached or is not available (unknown model, unreachable provider, no cluster node offers it), or
- answers `401`, `403`, `404`, `408`, `429` or any `5xx`.

Other errors, such as `400` for a bad request, are returned to the client without trying further targets. The last target's answer is always returned, whatever its status. Within one target, a cluster worker that fails to answer is marked offline and up to two other workers are tried.

### Errors

Errors on `/v1` use the OpenAI error shape, with the HTTP status repeated in `code`:

```json
{ "error": { "message": "Model 'qwen3-80b' was not found in the Enif model library.", "type": "model_not_found", "code": 404 } }
```

`/v1/messages` answers errors in the Anthropic shape:

```json
{ "type": "error", "error": { "type": "not_found_error", "message": "Model 'qwen3-80b' was not found in the Enif model library." } }
```

When the target speaks the client's protocol, its own error body and status are returned unchanged.

| Status | OpenAI `type` | Anthropic `type` | Typical cause |
|---|---|---|---|
| `400` | `invalid_request_error` | `invalid_request_error` | The backend rejected the request |
| `401` | `authentication_error` | `authentication_error` | Missing or invalid API key (protected `/v1` only) |
| `403` | `authentication_error` / `permission_error` | `permission_error` | Viewer key or viewer session, or missing CSRF header with a session cookie (protected `/v1` only) |
| `404` | `model_not_found` | `not_found_error` | Unknown model, or model not loaded with load on request off |
| `429` | `rate_limit_error` | `rate_limit_error` | The model-swap queue is full (`server.max_queue_length`) |
| `502` | `server_error` | `api_error` | Backend or provider unreachable |
| `503` | `server_error` | `overloaded_error` | Waited longer than `server.queue_timeout_secs` for a model, model failed to load, no cluster node offers the model, preset without targets, nothing loaded for `default` |

Treat `429` and `503` as temporary. When Enif itself produces them, the response carries `Retry-After: 5`, so clients that honour the header wait five seconds before they retry. Error answers that a target returns unchanged do not get the header added.

### CORS

Browser apps on other origins can call `/v1` directly when `server.cors_enabled` is `true` (the default). Enif then answers preflight requests and adds CORS headers that allow any origin, the methods `GET`, `POST`, `OPTIONS` and `DELETE`, and any request header. Credentials (cookies) are not allowed cross-origin, so such apps must use an API key. Preflight `OPTIONS` requests skip authentication.

CORS applies only to `/v1`. `/enif`, `/api` and `/health` never send CORS headers. Changing `cors_enabled` requires a gateway restart (see [`PUT /api/config`](#put-apiconfig)).

### Request size

`/v1` accepts request bodies up to 64 MiB, enough for several base64 images or a very long agent conversation. Larger requests are rejected with `413 Payload Too Large`. If a reverse proxy sits in front of Enif, its own limit applies first; see [Running behind an HTTPS reverse proxy](security.md#running-behind-an-https-reverse-proxy).

## Health

| Method | Path | Auth | Response |
|---|---|---|---|
| `GET` | `/health` | None | `{"status":"ok","service":"enif"}` |
| `GET` | `/ping` | None | Readiness probe for serverless load balancers (also served on `PORT_HEALTH` when set): `204` while starting/preloading, `200` when ready, `503` on startup failure |

`/health` only says that the HTTP server answers. `/ping` tracks startup and optional `ENIF_PRELOAD_MODEL` completion for load-balancing serverless platforms (see [Cloud deployment](cloud-deployment.md)). For runtime, GPU and model state use [`GET /enif/status`](#get-enifstatus) with a viewer key.

```bash
curl -fsS $ENIF/health
```

## Control API (`/enif`)

These routes are what the `enif` CLI (`enif ps`, `enif load`, `enif unload`) and cluster masters use. `GET` routes need the viewer role, `POST` routes the operator role. Errors use the OpenAI error shape; authentication failures are always `401` and missing roles `403 permission_error`.

### GET /enif/status

Server status, hardware, loaded slots and scheduler state. A cluster master polls this on every worker.

```bash
curl -s -H "Authorization: Bearer $KEY" $ENIF/enif/status
```

| Field | Meaning |
|---|---|
| `running` | Always `true` |
| `host`, `port` | Configured listen address |
| `cors_enabled`, `jit_load`, `idle_ttl_secs` | Current settings |
| `auth_enabled` | Whether `/v1` currently requires credentials |
| `local_models_count` | Number of models in the library (including variants) |
| `runtime` | The `llama-server` Enif would use: `path`, `backend`, `source` (`custom`, `managed`, `system_path`), `version`; `null` if none is installed |
| `hardware` | OS, CPU, RAM and GPUs (same shape as the `hardware` event) |
| `slots` | Loaded models (see [Slot fields](#slot-fields)) |
| `scheduler` | `models` (`model_id`, `phase`: `loading`/`ready`/`draining`/`unloading`, `in_flight`, `vram_bytes`), `queue` (`model_id`, `waiting_ms`), `vram_budget_bytes`, `max_loaded_models` |

#### Slot fields

`slot_id`, `model_id`, `display_name`, `model_path`, `port` (the loopback port of the `llama-server` process), `pid`, `backend`, `preset` (the load preset used), `moe_plan`, `launch_notes` (settings Enif adjusted itself: `mtp_off_experts_in_ram`, `mtp_limited_experts_in_ram`, `more_cache_checkpoints`), `estimated_vram_bytes`, `vram_breakdown` (`weights_bytes`, `kv_cache_bytes`, `compute_bytes`), `measured_vram_bytes`, `status` (`loading`, `ready`, `unloading` or `{"error": "..."}`), `loaded_at`, `last_used_at`, `requests_served`, `recent_logs` (last lines of the process output).

### GET /enif/logs

The in-memory request log: up to 250 entries, newest first. It is cleared on restart; long-term numbers are in [`GET /api/stats`](#get-apistats).

| Field | Meaning |
|---|---|
| `id`, `timestamp`, `method`, `path` | Request identity; `path` is the client endpoint, for example `/v1/messages` |
| `model` | Model that served it (`<provider>/<model>` for providers, the resolved id otherwise) |
| `status`, `error` | HTTP status and error message |
| `streaming` | Whether the client streamed |
| `duration_ms`, `ttft_ms`, `queue_ms` | Total time, time to first token, time waiting in the model-swap queue (including the model load) |
| `prompt_tokens`, `completion_tokens`, `cached_tokens`, `cache_write_tokens` | Token counts |
| `tokens_per_sec`, `prefill_tps` | Generation and prompt processing speed |
| `request_preview`, `response_preview` | First few hundred characters |
| `node` | Cluster worker that served it (`null` = this server) |
| `client` | Account name, `key:<name>` for API keys, `api-key` for the legacy key, `local-admin`, or the client IP |
| `provider`, `preset`, `cost_usd` | External provider, routing preset the client asked for, estimated cost |

### GET /enif/models

The local model library with a VRAM estimate per model under its current load preset. Cluster masters use it to see what a worker offers.

```json
[{ "id": "qwen3-30b-a3b", "display_name": "Qwen3 30B A3B", "total_bytes": 18556000000, "estimated_vram_bytes": 21400000000 }]
```

### POST /enif/models/load

Loads a model and waits until it is ready. Body:

| Field | Meaning |
|---|---|
| `model_id` | Any name the library lookup accepts, including unique partial names. Enif resolves it first, so the saved preset of the model it matches is used. No match, or several, gives `404 model_not_found`. |
| `overrides` | Optional. Preset fields to change for this load only, applied on top of the model's saved preset, for example `{"context_length": 32768, "kv_cache_k": "q8_0"}`. Field names and values are those of `config.toml` (see [Load presets](presets.md)). An unknown field name or an invalid value gives `400`. |
| `preset` | Optional. A complete load preset that replaces the saved one for this load (see [`POST /api/presets`](#post-apipresets) for the caveat about partial presets). When given, `overrides` is ignored. |

Without `overrides` or `preset`, the model loads with its saved preset. Changing `extra_args` from the saved value requires admin (`403`). Returns the slot (see [Slot fields](#slot-fields)); load errors return `500` with the reason. `enif load` sends only the flags you give as `overrides`.

```bash
curl -s -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model_id":"qwen3-30b-a3b", "overrides": {"context_length": 32768}}' $ENIF/enif/models/load
```

### POST /enif/models/unload

Body: `{"model_id": "<exact id>"}` or `{"all": true}`. Returns `{"unloaded": "<id>"}` or `{"unloaded": "all"}`; `404` if that model is not loaded, `400` if neither field is given. Requests still running on the model are cancelled.

## Management API (`/api`)

The web UI is built entirely on these routes, so anything the UI can do is scriptable.

### Conventions

- **Authentication**: session cookie plus `X-CSRF-Token` on writes, or `Authorization: Bearer <key>` with a `viewer`, `operator` or `admin` scope key. Inference-scope keys get `403` on every route except `GET /api/auth/me`.
- **Errors** are `{"error": "<message>"}` with these statuses: `400` invalid input, `401` not signed in or invalid key, `403` role too low, CSRF failure or local sign-in disabled, `404` not found, `409` conflict (already exists, already running), `429` rate limited, `502` upstream (Hugging Face, identity provider) failed, `500` saving failed.
- **Success** for actions without data is `{"ok": true}`.
- **Times** are RFC 3339 strings in UTC; sizes are bytes.
- Changes are written to `config.toml` (configuration, providers, presets, nodes, variants) or the account store `auth.json` (users, keys, sessions) immediately.

### Route summary

| Method | Path | Role |
|---|---|---|
| `GET` | `/api/auth/status` | None |
| `POST` | `/api/auth/setup` | None (first run only) |
| `POST` | `/api/auth/login` | None |
| `POST` | `/api/auth/logout` | None |
| `GET` | `/api/auth/me` | Any signed-in caller |
| `POST` | `/api/auth/password` | Signed-in account (session only) |
| `GET` | `/api/auth/oidc/login` | None |
| `GET` | `/api/auth/oidc/callback` | None |
| `GET` | `/api/state` | viewer |
| `GET` | `/api/events` | viewer |
| `GET` | `/api/config` | admin |
| `PUT` | `/api/config` | admin |
| `POST` | `/api/gateway/restart` | admin |
| `POST` | `/api/models/rescan` | operator |
| `POST` | `/api/models/import` | admin |
| `POST` | `/api/models/load` | operator |
| `POST` | `/api/models/unload` | operator |
| `POST` | `/api/presets` | operator (admin to change `extra_args`) |
| `POST` | `/api/presets/estimate` | viewer |
| `GET` | `/api/tune` | viewer |
| `POST` | `/api/tune` | operator |
| `DELETE` | `/api/tune` | operator |
| `POST` | `/api/tune/apply` | operator (admin if it changes `extra_args`) |
| `DELETE` | `/api/logs` | operator |
| `GET` | `/api/scheduler/history` | viewer |
| `GET` | `/api/stats.csv` | viewer |
| `GET` | `/api/stats` | viewer |
| `DELETE` | `/api/stats` | admin |
| `GET` | `/api/hf/search` | operator |
| `GET` | `/api/hf/files` | operator |
| `GET` | `/api/downloads` | viewer |
| `POST` | `/api/downloads` | operator |
| `DELETE` | `/api/downloads` | operator |
| `POST` | `/api/downloads/{id}/{action}` | operator |
| `POST` | `/api/runtime/install` | admin |
| `POST` | `/api/runtime/rollback` | admin |
| `GET` | `/api/convert/tools` | viewer |
| `POST` | `/api/convert/tools/install` | admin |
| `GET` | `/api/convert/hf` | operator |
| `POST` | `/api/convert/plan` | operator |
| `GET` | `/api/convert` | viewer |
| `POST` | `/api/convert` | operator (admin for `local_dir`, `calibration_file` or `delete_source`) |
| `DELETE` | `/api/convert` | operator |
| `GET` | `/api/users` | admin |
| `POST` | `/api/users` | admin |
| `PATCH` | `/api/users/{id}` | admin |
| `DELETE` | `/api/users/{id}` | admin |
| `GET` | `/api/keys` | admin |
| `POST` | `/api/keys` | admin (supports optional `rate_limit_rpm`, `rate_limit_tpm`, `allowed_models`) |
| `PATCH` | `/api/keys/{id}` | admin (update or clear per-key rate limits and `allowed_models`) |
| `DELETE` | `/api/keys/{id}` | admin |
| `GET` | `/api/cluster` | viewer |
| `PUT` | `/api/cluster` | admin |
| `POST` | `/api/cluster/nodes` | admin |
| `POST` | `/api/cluster/register` | operator (requires `allow_worker_registration = true`) |
| `PATCH` | `/api/cluster/nodes/{name}` | admin |
| `DELETE` | `/api/cluster/nodes/{name}` | admin |
| `POST` | `/api/cluster/test` | admin |
| `POST` | [`/api/cluster/replicas`](#post-apiclusterreplicas) | Operator or Admin API key, imports enabled on receiver |
| `GET` | `/api/providers` | viewer |
| `POST` | `/api/providers` | admin |
| `POST` | `/api/providers/discover` | admin |
| `PATCH` | `/api/providers/{name}` | admin |
| `DELETE` | `/api/providers/{name}` | admin |
| `POST` | `/api/routing/simulate` | viewer |
| `GET` | `/api/routing/presets` | viewer |
| `PUT` | `/api/routing/presets` | admin |
| `POST` | `/api/variants` | admin |
| `DELETE` | `/api/variants/{id}` | admin |

### Sign-in and accounts (`/api/auth`)

#### GET /api/auth/status

Public. Tells a client which sign-in options exist and who it is.

```json
{
  "setup_required": false,
  "setup_requires_token": false,
  "local_login": true,
  "oidc": { "name": "Company SSO" },
  "proxy": false,
  "me": null,
  "version": "0.1.0"
}
```

`oidc` is `null` when single sign-on is off. `me` is the caller (see below) or `null` when anonymous.

#### POST /api/auth/setup

Creates the first admin account and signs it in. Body: `username`, `password`, and `token` (the setup token; required unless the caller is a direct loopback client). Returns the same body as login plus the session cookie. Errors: `409` setup already complete, `403` invalid setup token, `400` invalid username or password too short, `429` too many attempts.

#### POST /api/auth/login

Body: `{"username": "...", "password": "..."}`. Sets the `enif_session` cookie and returns the caller:

```json
{
  "user": { "id": "7c0d...", "username": "admin", "display_name": null, "email": null, "role": "admin",
            "disabled": false, "has_password": true, "sso_linked": false,
            "created_at": "2026-11-02T08:15:00Z", "last_login_at": "2026-12-14T09:00:00Z" },
  "username": "admin",
  "role": "admin",
  "source": "session",
  "csrf_token": "b1e4..."
}
```

`source` is one of `session`, `api_key`, `legacy_key`, `proxy`, `local_trust`, `local_token`. `role` is `null` for inference-only keys. Errors: `401` wrong credentials (also for disabled accounts and accounts without a password), `403` local password sign-in disabled (`auth.local_login = false`), `429` rate limited.

#### POST /api/auth/logout

Ends the session of the cookie sent (if any) and clears the cookie. Always returns `{"ok": true}`.

#### GET /api/auth/me

Returns the caller in the same shape as login. Works with any credential, including API keys (`user` is the key's creator, if any).

#### POST /api/auth/password

Changes the signed-in account's own password. Body: `{"current": "...", "new": "..."}`; `current` is required if the account already has a password. Only works with a session cookie (`400` otherwise). All other sessions of the account are signed out; the response carries a fresh session cookie and CSRF token in the login shape.

#### GET /api/auth/oidc/login and /api/auth/oidc/callback

Browser redirects for single sign-on (OpenID Connect). `GET /api/auth/oidc/login?next=/models` redirects to the identity provider and sets a short-lived `enif_oidc` state cookie (10 minutes). The provider redirects back to `/api/auth/oidc/callback`, which sets the session cookie and redirects to `next` (only plain same-site paths are accepted) or `/`. Failures redirect to `/login?error=<message>`. The callback URL is built from `web.public_url` when set, otherwise from the request's `Host` header. Setup is described in [Security](security.md).

### State and live events

#### GET /api/state

Everything the web UI needs to draw its first screen, in one call:

```json
{
  "snapshot": {
    "version": "0.1.0",
    "gateway": { "running": true, "endpoint": "http://0.0.0.0:1234/v1", "error": null },
    "hardware": { "...": "..." },
    "runtime": { "path": "/var/lib/enif/runtime/...", "backend": "cuda", "source": "managed", "version": "..." },
    "runtime_install": { "active": false, "backend": null, "downloaded": 0, "total": 0, "message": "", "error": null },
    "models": [ "...LocalModel..." ],
    "slots": [ "...slot..." ],
    "scheduler": { "...": "..." },
    "logs": [ "...request log entries, newest first..." ],
    "downloads": [ "...download..." ],
    "cluster": { "enabled": false, "serve_locally": true, "nodes": [] }
  },
  "config": { "config": { "...": "..." }, "secrets": { "hf_token": false, "api_key": false, "oidc_client_secret": false }, "inference_auth_required": true },
  "me": { "...": "same shape as /api/auth/me" }
}
```

A **LocalModel** has `id`, `display_name`, `path`, `shard_paths`, `total_bytes`, `modified_at`, `quant`, `metadata` (GGUF facts such as `architecture`, `block_count`, `context_length`, `expert_count`, `parameter_count`, `is_embedding_model`, `supports_vision`), `mmproj_path`, `mmproj_bytes`, `draft_path`, `draft_bytes`, `variant_of` (base model id for variants) and `source_repo`. `config` has the same redacted shape as [`GET /api/config`](#get-apiconfig).

#### GET /api/events

A server-sent event stream of live changes. Each message is a single unnamed `data:` line holding `{"type": "...", "data": ...}`. The stream sends a keep-alive comment every 15 seconds and re-checks the caller's credentials every 30 seconds (it closes when the session ends or the key is revoked). Events that a slow client misses are skipped, not queued, so on reconnect fetch `/api/state` again.

```bash
curl -N -H "Authorization: Bearer $KEY" $ENIF/api/events
```

```text
data: {"type":"scheduler","data":{"models":[{"model_id":"qwen3-30b-a3b","phase":"ready","in_flight":1,"vram_bytes":21400000000}],"queue":[],"vram_budget_bytes":23000000000,"max_loaded_models":2}}

data: {"type":"model_load_finished","data":{"model_id":"gemma-4-26b","error":null}}
```

| `type` | `data` | When |
|---|---|---|
| `hardware` | Hardware snapshot (CPU, RAM, GPUs with VRAM use and `details`: load, temperature, power, fan, clocks, PCIe link, performance state, cores, driver, firmware/VBIOS, compute capability, PCI bus ID) | Every 2 seconds |
| `slots` | Array of slots | Every 2 seconds, and after loads and unloads |
| `scheduler` | Scheduler snapshot | Every 2 seconds |
| `cluster` | Cluster view (as [`GET /api/cluster`](#get-apicluster)) | Every 2 seconds while cluster mode is on or nodes are configured |
| `logs` | The full request log (up to 250 entries, newest first) | When a new request finished; `[]` after the log is cleared |
| `downloads` | Array of downloads | Every 2 seconds while a download is queued, running or verifying (once more after the last one ends), and on every download action |
| `models` | Array of LocalModel | After a rescan, import, finished download or variant change |
| `model_load_finished` | `{"model_id", "error"}` (`error` is `null` on success) | A background load started by [`POST /api/models/load`](#post-apimodelsload) finished |
| `gateway` | `{"running", "endpoint", "error"}` | The HTTP gateway started, stopped or failed to bind |
| `runtime` | Runtime binary or `null` | After a config change, runtime install or rollback |
| `runtime_install` | `{"active", "backend", "downloaded", "total", "message", "error"}` | Progress of a runtime install |
| `config_changed` | (no `data`) | Any configuration change |
| `toast` | `{"message", "is_error"}` | A notification for the user |

A **download** has `id`, `repo_id`, `display_name`, `quant`, `dest_dir`, `downloaded_bytes`, `total_bytes`, `speed_bytes_per_sec`, `status` (`queued`, `downloading`, `paused`, `verifying`, `completed`, `cancelled` or `{"failed": "<reason>"}`), `started_at` and `completed_files`.

### Configuration

#### GET /api/config

Returns the configuration with secrets removed:

```json
{
  "config": { "models_dir": "/var/lib/enif/models", "server": { "host": "0.0.0.0", "port": 1234, "...": "..." }, "...": "..." },
  "secrets": { "hf_token": true, "api_key": false, "oidc_client_secret": true },
  "inference_auth_required": true
}
```

`hf_token`, `server.api_key` and the single sign-on client secret are removed from `config`, as are provider and cluster node keys; `secrets` tells which of the first three are set. Every setting is described in [Configuration](configuration.md).

#### PUT /api/config

Replaces the configuration. Body:

```json
{
  "config": { "...the complete configuration object..." },
  "secrets": { "hf_token": "hf_...", "api_key": "", "oidc_client_secret": null }
}
```

- `config` must be **complete**: any section or field you leave out is reset to its default. Fetch it with `GET /api/config`, change what you need, and send the `config` object back.
- `secrets` is optional. For each secret, leave it out or send `null` to keep the stored value, send `""` to remove it, or send a new string. Do not echo the `secrets` object from `GET /api/config`: it contains booleans, which are rejected.
- Cluster nodes, providers and routing presets in the body are ignored; they have their own routes.
- At least one sign-in method (local accounts, single sign-on or proxy) must stay enabled, otherwise `400`.

Returns `{"restart_required": true}` when `server.host`, `server.port`, `server.cors_enabled` or `web.enabled` changed. These take effect after [`POST /api/gateway/restart`](#post-apigatewayrestart).

```bash
curl -s -H "Authorization: Bearer $KEY" $ENIF/api/config \
  | jq '{config: (.config | .server.idle_ttl_secs = 900)}' \
  | curl -s -X PUT -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
      --data-binary @- $ENIF/api/config
```

#### POST /api/gateway/restart

Restarts the HTTP listener with the current configuration about 300 ms after answering, so the response still reaches you. Returns the new address, `{"host": "0.0.0.0", "port": 1234}`. Loaded models keep running. If the new address cannot be bound, the `gateway` event reports the error.

### Models

#### POST /api/models/rescan

Scans the model folders again. Returns `{"count": 12}` and emits a `models` event.

#### POST /api/models/import

Admin only, because it reads a path on the server. Body: `{"path": "/data/incoming/model-Q4_K_M.gguf", "copy": false}`. With `copy: true` the file is copied into the models folder; with `copy: false` it stays where it is, and its folder is added to `extra_model_dirs` if it is not already a model folder. Returns `{"model": LocalModel}`; `400` with the reason on failure.

#### POST /api/models/load

Starts loading in the background and returns `202 {"accepted": true}` at once. The result arrives as a `model_load_finished` event. Body: `model_id` (the **exact** id; `404` otherwise) and an optional `preset` that replaces the saved one for this load. Changing `extra_args` from the saved value requires admin (`403`).

```bash
curl -s -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model_id":"qwen3-30b-a3b"}' $ENIF/api/models/load
```

#### POST /api/models/unload

Body: `{"model_id": "qwen3-30b-a3b"}` or `{"all": true}`. Returns `{"ok": true}`; `404` if the model is not loaded. Unloading is immediate: requests still running on that model are cancelled. A model that is still loading is unloaded as soon as its load finishes.

### Load presets

A load preset is the set of `llama-server` settings a model starts with (GPU layers, context, KV cache type, MoE expert placement, sampling defaults, extra arguments). Its fields are described in [Load presets](presets.md).

#### POST /api/presets

Saves a preset. Body:

| Field | Meaning |
|---|---|
| `model_id` | Model to save it for; `null` or absent edits the default preset that models without their own use |
| `preset` | The preset; `null` or absent resets the model to the default preset (or, with no `model_id`, resets the default preset to built-in values) |

Missing fields inside `preset` take the **built-in** defaults, not the model's saved values, so send the complete preset (from `config.model_presets[<id>]` or `config.default_preset` in `GET /api/state`). Operators may save presets but not change `extra_args` (verbatim `llama-server` arguments can write files or rebind ports); that needs admin. Returns `{"ok": true}`. The new preset applies the next time the model loads.

#### POST /api/presets/estimate

Estimates GPU memory for a model with a given preset, without loading it. Body: `{"model_id": "<exact id>", "preset": {...}}`. The estimate uses the total GPU memory and the RAM available right now (like the launch planner), so `available_ram_bytes` is the free RAM, not the installed amount.

```json
{
  "weights_bytes": 17200000000,
  "kv_cache_bytes": 3100000000,
  "compute_overhead_bytes": 900000000,
  "total_required_bytes": 21200000000,
  "available_vram_bytes": 25769803776,
  "available_ram_bytes": 68719476736,
  "fit": "full_gpu",
  "recommended_gpu_layers": 48,
  "total_layers": 48,
  "moe_plan": null
}
```

`fit` is `full_gpu`, `partial_offload`, `nvme_streaming`, `too_large` or `unknown`. For mixture-of-experts models, `moe_plan` shows where the experts would go (`action`: `none`, `all_cpu` or `{"first_n_layers": n}`), the expert cache size in MiB, and the bytes of experts kept in system RAM.

### Auto-tune

Auto-tune loads a model several times with different settings and measures prompt processing and generation speed. Background and interpretation are in [Load presets](presets.md).

#### GET /api/tune

The current or last run, or `null` if none ran since the server started:

```json
{
  "model_id": "qwen3-30b-a3b",
  "phase": "done",
  "stop_reason": null,
  "error": null,
  "restore_error": null,
  "started_at": "2026-12-14T09:00:00Z",
  "finished_at": "2026-12-14T09:11:42Z",
  "planned": 7,
  "trials": [
    { "preset": { "...": "..." }, "baseline": true, "running": false, "moe_action": { "first_n_layers": 20 },
      "moe_cache_mib": 2048, "prefill_tps": 1450.2, "decode_tps": 61.8, "prompt_tokens": 4096, "error": null }
  ],
  "best_balanced": 3,
  "best_replies": 3,
  "best_long_prompts": 1
}
```

`phase` is `running`, `done`, `stopped` or `failed`; `stop_reason` is `cancelled` or `other_requests` (traffic arrived). `restore_error` says why the model could not be put back after the run, otherwise it is `null`. The `best_*` fields are indexes into `trials`.

#### POST /api/tune

Starts a run. Body: `{"model_id": "qwen3-30b-a3b"}` (the library lookup accepts unique partial names). Returns the initial status. Errors: `404` no unique model matches, `409` a run is already in progress or the server is busy (auto-tune needs an idle server).

#### DELETE /api/tune

Stops the running run. Returns `{"ok": true}`.

#### POST /api/tune/apply

Saves one trial's preset as the model's preset. Body: `{"index": 3}` (zero-based index into `trials`; the trial must have finished both measurements). Returns `{"ok": true}`; `404` if there is no such finished trial.

### Request log and statistics

#### DELETE /api/logs

Clears the in-memory request log. Statistics are not affected. Returns `{"ok": true}`. (The log itself is read through `/api/state`, the `logs` event or [`GET /enif/logs`](#get-eniflogs).)

#### POST /api/routing/simulate

Send an OpenAI-style chat request body. The response includes the preset, one-based rule number (null for no rule), ordered targets and effective settings. The preview uses saved rules and makes no model request.

#### GET /api/scheduler/history

Returns the latest 100 scheduling events in reverse order as arrays of Unix seconds, model ID and a description. History is held in memory.

#### GET /api/stats.csv

Returns a CSV attachment containing every matching model with request and error counts, input and output tokens, estimated USD cost, image count, reported audio seconds and fallback attempts. Accepts the same filters as the JSON report.

#### GET /api/stats

The optional `model`, `client` and `route` parameters match exact breakdown keys. Filters apply together to requests and failures. GPU data always covers the host. Totals include `images`, `fallbacks`, `audio_seconds` and `audio_rtf`. The last field is wall time divided by audio time for requests reporting duration, or null when unavailable.

Usage statistics from hourly aggregates kept on disk for 90 days. Query parameter `range`: `24h` (default), `7d`, `30d` or `90d`.

```bash
curl -s -H "Authorization: Bearer $KEY" "$ENIF/api/stats?range=7d"
```

| Field | Meaning |
|---|---|
| `range`, `from`, `to` | The window, aligned to whole chart steps |
| `step_hours` | Hours per series point: 1 for `24h`, 6 for `7d`, 24 for `30d` and `90d` |
| `totals` | Summary (see below) |
| `series` | One point per step: `start`, `requests`, `errors`, `prompt_tokens`, `completion_tokens`, `cost_usd`, `cached_tokens`, `latency_p95_ms` |
| `by_model`, `by_client`, `by_route`, `by_preset`, `by_endpoint`, `by_status` | Top 25 entries each, sorted by requests: `key` plus all summary fields. `by_route` keys are `local`, a cluster node name or a provider name; `by_client` keys are account names, `key:<name>`, or IP addresses (`anonymous` if unknown) |
| `failures` | The latest 50 failed requests in the window: `timestamp`, `model`, `client`, `route`, `endpoint`, `status`, `error` (kept in memory only) |
| `gpus` | Per-GPU hardware history over the window: `index`, `name`, `vram_total_bytes`, `samples`, range average/peak readings (`avg_utilization_percent`, `peak_utilization_percent`, `avg_vram_used_bytes`, `peak_vram_used_bytes`, `avg_temperature_c`, `peak_temperature_c`, `avg_power_watts`, `peak_power_watts`), `series` (aligned to `step_hours`, persisted 90 days in `gpu-YYYY-MM-DD.json`) and, on `range=24h`, `recent` (60 per-minute points kept in memory) |

Summary fields: `requests`, `errors`, `error_rate` (0 to 1), `prompt_tokens`, `completion_tokens`, `cost_usd`, `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `ttft_p50_ms`, `ttft_p95_ms` (percentiles are approximate, from latency buckets), `avg_tokens_per_sec`, `avg_queue_ms`, `queued_requests`, `cached_tokens`, `cache_write_tokens`, `cache_hit_rate` (share of prompt tokens served from a cache, over requests that report caching), `avg_prefill_tokens_per_sec`.

#### DELETE /api/stats

Admin only. Deletes all usage statistics, including the files on disk. Returns `{"ok": true}`.

### Hugging Face and downloads

#### GET /api/hf/search

Searches Hugging Face for GGUF or Safetensors repositories. Query parameters: `q` (required), optional `format` (`gguf` default or `safetensors`), optional `sort` (`trending`, `downloads` default, `likes`, `last_modified`, `created_at` or `size`), and optional `direction` (`asc` or `desc` default). Returns up to 20 results enriched with creation/modification timestamps and primary file-size summaries (plus `files_unavailable` when a repo tree lookup fails):

```json
{ "results": [{ "id": "org/Qwen3-30B-A3B-GGUF", "author": "org", "downloads": 120000, "likes": 340,
                "created_at": "2026-09-15T10:00:00Z", "last_modified": "2026-10-01T12:00:00Z",
                "tags": ["gguf"], "gated": false, "smallest_file_bytes": 18556000000 }] }
```

#### GET /api/hf/files

Lists the downloadable GGUF options of a repository. Query: `repo`. Returns `{"files": [option, ...]}`, where each option has `repo_id`, `display_name`, `quant`, `total_bytes`, `parts` (`rfilename`, `size`, `sha256`; split files have several parts), `is_mmproj` (vision projector) and `is_auxiliary`. Hugging Face failures return `502`. Gated repositories need `hf_token` in the configuration.

#### POST /api/downloads

Starts a download into the models folder. Body: `{"option": <one option from /api/hf/files, unchanged>}`. Returns `{"id": "<uuid>"}`. Progress arrives as `downloads` events; when it completes, the library is rescanned.

```bash
OPTION=$(curl -s -H "Authorization: Bearer $KEY" "$ENIF/api/hf/files?repo=org/Qwen3-30B-A3B-GGUF" \
  | jq '.files[] | select(.quant == "Q4_K_M")')
curl -s -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d "{\"option\": $OPTION}" $ENIF/api/downloads
```

#### GET /api/downloads, DELETE /api/downloads, POST /api/downloads/{id}/{action}

- `GET /api/downloads` returns `{"downloads": [...]}` (download shape in [GET /api/events](#get-apievents)).
- `DELETE /api/downloads` removes finished entries from the list. Returns `{"ok": true}`.
- `POST /api/downloads/{id}/pause`, `/resume` or `/cancel` controls one download. Returns `{"ok": true}`; any other action is `400`.

### Runtime

#### POST /api/runtime/install

Downloads and installs a managed runtime build. Body: `{"engine": "llama_cpp", "backend": "cuda", "channel": "enif_fork", "build": "enif-b1"}`. `engine` is optional (`llama_cpp` default, `whisper_cpp`, `stable_diffusion_cpp`, or `onnx`). `backend` is `auto`, `cuda`, `vulkan`, `rocm`, `metal` or `cpu`; `auto` follows `backend_preference` from the configuration, and only when that is `auto` too the backend recommended for the hardware. `channel` is optional (`"official"` or `"enif_fork"`, `llama_cpp` only). On Linux x86_64, a `llama.cpp` release without a CUDA build gets its Vulkan build installed under `runtime/vulkan` instead, reported as Vulkan. `build` is optional (default: the pinned build, otherwise the newest). Returns `202 {"accepted": true}`; progress arrives as `runtime_install` events. `409` if an install is already running. See [Installation](installation.md) for how builds are verified and kept.

#### POST /api/runtime/rollback

Switches back to the previously installed build for an engine and backend. Body: `{"engine": "llama_cpp", "backend": "cuda"}` (`engine` defaults to `llama_cpp`; `auto` follows `backend_preference`, like install). Models loaded from then on use that build; loaded models keep theirs until they reload. Returns `{"ok": true, "build": "b13150"}`; `400` with the reason if there is nothing to roll back to.

### Model conversion and quantization

Endpoints for quantizing local GGUF models (with optional `llama-imatrix`) and converting Safetensors checkpoints to GGUF or MLX. Only one conversion job runs at a time per node; live updates arrive as `converter_tools`, `converter_install` and `convert` events. All conversion endpoints except `GET /api/convert/hf` accept an optional `?node=<worker>` query parameter to forward the request to an online cluster worker.

#### GET /api/convert/tools

Viewer role. Accepts optional `?node=<worker>`. Returns discovered `llama-quantize` and `llama-imatrix` paths alongside managed converter tool status (`gguf_converter` and `mlx_converter`, each with `supported`, `unsupported_reason`, `installed`, `version`, `python_path`, `script_path` and `uv_path`).

#### POST /api/convert/tools/install

Admin role. Accepts optional `?node=<worker>`. Downloads `uv` and creates the isolated Python 3.12 virtual environment for a converter toolchain. Body: `{"kind": "gguf_converter"}` or `{"kind": "mlx_converter"}`. Returns `202 {"accepted": true}`; progress arrives as `converter_install` events. Errors: `409` if an install is already running, `400` if unsupported (for example `mlx_converter` outside Apple Silicon macOS).

#### GET /api/convert/hf

Operator role. Query: `repo` (Hugging Face repository id) and optional `revision` (branch, tag or commit). Inspects root-level `.safetensors` weights and companion config/tokenizer files and returns `repo_id`, `files`, `total_bytes`, `safetensors_count`, `has_config` and `has_tokenizer`.

#### POST /api/convert/plan

Operator role. Accepts optional `?node=<worker>` and a conversion request body (same shape as `POST /api/convert`) and returns a pre-flight `QuantPlanEstimate`: `recommended_quant`, `recipe`, `estimated_output_bytes`, `estimated_peak_scratch_bytes`, `available_disk_bytes`, `disk_space_ok`, `estimated_fit`, `source_is_lossy`, `warnings` and `tensor_type_rules`.

#### GET /api/convert, POST /api/convert, DELETE /api/convert

- `GET /api/convert` (viewer, optional `?node=<worker>`) returns the active or last `ConvertJobStatus`, or `null` if none ran since startup. Progress is `0.0` to `1.0`, phases are `queued`, `downloading`, `converting`, `imatrix`, `quantizing`, `verifying`, `done`, `cancelled` and `failed`, and `logs` holds the latest 100 lines.
- `POST /api/convert` (operator, optional `?node=<worker>`) starts a conversion job and returns `202` with the initial `ConvertJobStatus`. Fields: `kind` (`quantize_gguf`, `safetensors_to_gguf` or `safetensors_to_mlx`), `model_id` (for `quantize_gguf`), `source` (`{"type":"hugging_face","repo_id":"...","revision":"..."}` with optional `revision`, or `{"type":"local_dir","path":"..."}`), `out_type` (`q8_0`, `bf16`, `f16` or `f32`), `quantize_after`, `recipe` (`fit_server`, `standard`, `smart_moe_dynamic` or `custom`), `quant`, `tensor_type_rules`, `imatrix`, `mlx` (`bits`, `group_size`, `dtype`), `threads`, `allow_requantize`, `delete_source`, `keep_intermediate`, `keep_source_download` and `output_name`. **Admin is required** whenever `source.type` is `local_dir`, `imatrix.calibration_file` is set, or `delete_source` is `true`. Errors: `409` if a job is already running or the server is busy, `400` for missing tools, invalid parameters or insufficient disk space, `404` if a source model or path is missing.
- `DELETE /api/convert` (operator, optional `?node=<worker>`) requests cancellation of the active conversion job and cleans up scratch files. Returns `{"ok": true}`.

### Users

All user routes need admin. A **user** has `id`, `username`, `display_name`, `email`, `role`, `disabled`, `has_password`, `sso_linked`, `created_at` and `last_login_at`; password hashes are never returned.

| Route | Body | Returns |
|---|---|---|
| `GET /api/users` | | `{"users": [user, ...]}` |
| `POST /api/users` | `{"username": "jane", "password": "a-long-password", "role": "operator"}`; leave `password` out for accounts that only sign in through single sign-on or the proxy | The new user; `409` if the name exists (case-insensitive), `400` for invalid names or short passwords |
| `PATCH /api/users/{id}` | Any of `role`, `disabled`, `password` | The updated user. Disabling or setting a password signs the user out everywhere |
| `DELETE /api/users/{id}` | | `{"ok": true}`. Also deletes the user's sessions and API keys. You cannot delete yourself |

The last enabled admin cannot be demoted, disabled or deleted (`400`).

```bash
curl -s -X PATCH -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"role":"viewer"}' $ENIF/api/users/7c0d1f2e-0000-4000-8000-000000000001
```

### API keys

All key routes need admin.

| Route | Body | Returns |
|---|---|---|
| `GET /api/keys` | | `{"keys": [key, ...]}` |
| `POST /api/keys` | `{"name": "open-webui", "scope": "inference", "expires_in_days": 90}`; `scope` is `inference`, `viewer`, `operator` or `admin`; `expires_in_days` is optional (at most 3650) | `{"key": key, "secret": "enif_..."}`. The secret is shown only here |
| `DELETE /api/keys/{id}` | | `{"ok": true}`; `404` if unknown |

A **key** has `id`, `name`, `display` (the first characters, such as `enif_1a2b3c4d…`), `scope`, `created_by` (username or `null`), `created_at` and `expires_at`. Keys created here get the calling account as creator, which limits them to that account's role (see [Roles and key scopes](#roles-and-key-scopes)).

```bash
curl -s -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"name":"cluster-master","scope":"operator"}' $ENIF/api/keys
```

### Cluster

How load balancing works is described in [Cluster](cluster.md).

#### GET /api/cluster

```json
{
  "enabled": true,
  "serve_locally": true,
  "nodes": [{
    "name": "gpu-server-2",
    "url": "http://gpu-server-2:1234",
    "enabled": true,
    "health": "online",
    "error": null,
    "latency_ms": 3,
    "last_seen": "2026-12-14T09:30:02Z",
    "hardware": { "...": "..." },
    "slots": [],
    "scheduler": { "...": "..." },
    "models": [{ "id": "qwen3-30b-a3b", "display_name": "Qwen3 30B A3B", "total_bytes": 18556000000, "estimated_vram_bytes": 21400000000 }],
    "forwarding": 0
  }]
}
```

`health` is `online`, `offline`, `unauthorized` (the worker rejected the key), `disabled` or `pending` (not polled yet). `forwarding` counts requests the master is currently sending to the node. Node keys are never returned.

The response also includes `accept_replicas`, `allow_worker_registration`, `replicate` (worker name to selected IDs), `transfers` (latest transfer status by worker), and node `converter_tools` capability status. Each scheduled model has a `placement` object with the selected device, reason, measured bytes by GPU UUID, learned profile, recovery count and latest inference check.

#### PUT /api/cluster

Include the optional booleans `accept_replicas` and `allow_worker_registration` to change this host's import or worker self-registration settings.

Body: `{"enabled": true, "serve_locally": false}` (both required). `serve_locally: false` makes this server only route requests. Returns `{"ok": true}`.

#### POST /api/cluster/nodes, PATCH and DELETE /api/cluster/nodes/{name}

- `POST /api/cluster/nodes` adds a worker: `{"name": "gpu-server-2", "url": "http://gpu-server-2:1234", "api_key": "enif_..."}`. Names are up to 48 letters, digits, `-`, `_` or `.`; the URL must be `http` or `https` with a host. The key should be an operator-scope key created on the worker. `409` if the name exists.
- `PATCH /api/cluster/nodes/{name}` changes any of `url`, `api_key` (`""` removes it, absent keeps it) and `enabled`.
- `DELETE /api/cluster/nodes/{name}` removes the node.

All return `{"ok": true}`; `404` for unknown names. Names in the path are matched ignoring case.

Set `replicate` in a node PATCH to replace its list of base model IDs (up to 512). An empty list disables future copies. A URL change clears the previous selection.

#### POST /api/cluster/register

Allows worker nodes on a private network (for example RunPod Instant Clusters) to self-register with the primary. Requires an **Operator** or **Admin** credential (`Authorization: Bearer <key>`) and `cluster.allow_worker_registration = true` (or `ENIF_CLUSTER_ALLOW_REGISTER=true`, auto-enabled when `ENIF_INSTANT_CLUSTER_MODE=cluster` and `NODE_RANK=0`).

Body: `{"name": "node-1", "url": "http://10.0.0.2:1234", "api_key": "enif_..."}` (`api_key` is optional; if omitted, the master falls back to `ENIF_CLUSTER_API_KEY`). Re-registering an existing name updates its URL and re-enables it idempotently, returning `{"ok": true, "name": "...", "url": "..."}`. See [Cloud deployment](cloud-deployment.md#4-instant-clusters-private-ens1-network).

#### POST /api/cluster/replicas

Worker-to-master connections are unnecessary. The master streams a bundle to this worker endpoint with an Operator or Admin management API key. The receiving worker requires `cluster.accept_replicas = true` and a named key. A browser session or shared inference key cannot authorize an upload. Enif handles the binary transfer automatically. See [Automatic model copies](cluster.md#automatic-model-copies).

#### POST /api/cluster/test

Tries a worker before you add it. Body: `{"url": "http://gpu-server-2:1234", "api_key": "enif_..."}`. Always answers `200`:

```json
{ "ok": true, "gpus": ["Example GPU 24G"], "vram_total_bytes": 25769803776, "models": 9, "loaded": 1 }
```

or `{"ok": false, "error": "..."}`.

### Providers

External model APIs that requests can be routed to. Concepts and templates are in [Providers and routing](providers-and-routing.md).

#### GET /api/providers

Returns an array (not wrapped in an object):

```json
[{
  "name": "openrouter",
  "kind": "open_ai",
  "base_url": "https://openrouter.ai/api/v1",
  "has_key": true,
  "enabled": true,
  "models": [{ "id": "qwen/qwen3-coder", "input_price_per_mtok": 0.2, "output_price_per_mtok": 0.8,
               "cached_price_per_mtok": null, "context_length": 262144 }],
  "headers": ["HTTP-Referer"]
}]
```

Keys are never returned (`has_key` instead), and of the extra `headers` only the names are shown, because values may carry credentials.

#### POST /api/providers

| Field | Required | Meaning |
|---|---|---|
| `name` | Yes | Up to 48 ASCII letters, digits, `-`, `_` or `.` (no `/`, because clients call `<name>/<model>`); unique, case-insensitive |
| `kind` | Yes | `open_ai` (any `/chat/completions` API), `anthropic` or `gemini` |
| `base_url` | No | API address including the version path; without one, the provider uses the official address for its kind: `https://api.openai.com/v1`, `https://api.anthropic.com/v1` or `https://generativelanguage.googleapis.com/v1beta` |
| `api_key` | No | Sent as `Authorization: Bearer` (OpenAI), `x-api-key` (Anthropic) or `x-goog-api-key` (Gemini) |
| `models` | No | Models to offer: `id` plus optional prices (USD per million tokens) and `context_length`. With a list, only these models can be called; without one, any `<name>/<model>` passes through |
| `headers` | No | Extra HTTP headers sent with every request, as an object |

Returns `{"ok": true}`; `409` if the name exists.

```bash
curl -s -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"name":"openrouter","kind":"open_ai","base_url":"https://openrouter.ai/api/v1",
       "api_key":"<provider key>","models":[{"id":"qwen/qwen3-coder"}]}' \
  $ENIF/api/providers
```

#### PATCH and DELETE /api/providers/{name}

`PATCH` changes any of `base_url`, `api_key` (`""` removes it, absent keeps it), `enabled`, `models` (replaces the list) and `headers` (replaces all headers). `DELETE` removes the provider. Both return `{"ok": true}`; `404` for unknown names. Names in the path are matched ignoring case.

#### POST /api/providers/discover

Asks a provider which models it offers, without saving anything. Body: `kind`, optional `base_url` and `api_key`, and optional `name` of a saved provider whose stored URL, key and headers are used for whatever you leave out. Always answers `200` with `{"ok": true, "models": [...]}` (OpenRouter-style lists include prices and context sizes) or `{"ok": false, "error": "HTTP 401: ..."}`. Gemini lists only models that support `generateContent`.

### Routing presets

#### GET /api/routing/presets

Returns the array of presets:

```json
[{
  "name": "coder",
  "description": "Local first, cloud fallback",
  "aliases": ["claude-*-haiku-*"],
  "targets": ["qwen3-30b-a3b", "openrouter/qwen/qwen3-coder"],
  "rules": [
    { "when": { "type": "long_context", "min_tokens": 60000 }, "targets": ["openrouter/qwen/qwen3-coder"] },
    { "when": { "type": "images" }, "targets": ["gemma-4-26b"] }
  ],
  "enabled": true
}]
```

Rule conditions: `{"type": "long_context", "min_tokens": n}` (estimated at four characters per token), `{"type": "tools"}`, `{"type": "images"}`, `{"type": "reasoning"}` (OpenAI `reasoning_effort` other than `"none"`, or Anthropic `thinking`).

#### PUT /api/routing/presets

Replaces the **whole list**. Names follow the provider name rules and must be unique (case-insensitive); every preset needs at least one target; blank targets and aliases are dropped, and rules with neither targets nor `settings` are removed. Optional `settings` (`reasoning_effort`, `temperature`, `top_p`, `max_tokens`, `override_client`) are validated (`0 <= temperature <= 2`, `0 <= top_p <= 1`, `max_tokens >= 1`). Returns `{"ok": true}`.

### Model variants

A variant is a second configuration of one model file under its own id, with its own load preset.

#### POST /api/variants

Body: `{"id": "qwen3-30b-a3b-long", "model": "qwen3-30b-a3b", "display_name": "Qwen3 30B long context"}`. `model` must be the exact id of a model file (not another variant). The id may use letters, digits and `- _ . / : +`, up to 120 characters, and must not clash with an existing model id (case-insensitive, `409`). The variant starts with a copy of the base model's preset. Returns `{"ok": true}` and rescans the library.

#### DELETE /api/variants/{id}

Removes the variant and its preset and unloads it if it is loaded. The id may contain `/`. Returns `{"ok": true}`; `404` if unknown.

```bash
curl -s -X DELETE -H "Authorization: Bearer $KEY" $ENIF/api/variants/qwen3-30b-a3b-long
```
