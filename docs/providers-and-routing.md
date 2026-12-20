# External providers and routing presets

This page covers two features that let Enif answer with more than your own GPUs. **Providers** add cloud and other model APIs (OpenAI, OpenRouter, Anthropic, Gemini, any OpenAI-compatible server) next to your local models. **Routing presets** are model names that Enif resolves itself: try a local model first and fall back to a provider, send long prompts to a long-context model, or catch fixed model names that a client insists on. Read it when you want a fallback for your local models, want to mix local and cloud models behind one API, or need a client with hard-coded model names to use your models.

Providers and presets are managed on the **Providers** and **Routing** pages and need the Admin role to change. Viewers and operators can see them.

## External providers

### Adding a provider

1. Open **Providers → Add provider**.
2. Pick a **Provider** template. It fills in the name, API type and address:

   | Template | Name | API type | API address |
   |---|---|---|---|
   | OpenAI | `openai` | OpenAI-compatible | `https://api.openai.com/v1` |
   | OpenRouter | `openrouter` | OpenAI-compatible | `https://openrouter.ai/api/v1` |
   | Anthropic | `anthropic` | Anthropic Messages | `https://api.anthropic.com/v1` |
   | Google Gemini | `gemini` | Gemini | `https://generativelanguage.googleapis.com/v1beta` |
   | DeepSeek | `deepseek` | OpenAI-compatible | `https://api.deepseek.com/v1` |
   | Groq | `groq` | OpenAI-compatible | `https://api.groq.com/openai/v1` |
   | Mistral | `mistral` | OpenAI-compatible | `https://api.mistral.ai/v1` |
   | Together | `together` | OpenAI-compatible | `https://api.together.xyz/v1` |
   | RunPod Serverless | `runpod-serverless` | OpenAI-compatible | `https://api.runpod.ai/v2/<ENDPOINT_ID>/openai/v1` |
   | RunPod GPU Pod | `runpod-pod` | OpenAI-compatible | `https://<POD_ID>-1234.proxy.runpod.net/v1` |
   | Vast.ai | `vast-ai` | OpenAI-compatible | `http://<HOST>:<PORT>/v1` |
   | Modal | `modal` | OpenAI-compatible | `https://<WORKSPACE>--enif-serve.modal.run/v1` |
   | Lambda Labs | `lambda-labs` | OpenAI-compatible | `http://<HOST>:1234/v1` |
   | Ollama | `ollama` | OpenAI-compatible | `http://localhost:11434/v1` |
   | Other (custom address) | your choice | your choice | your choice |

   Everything stays editable. The address is seen from the Enif server, so `localhost` in the Ollama template means the machine Enif runs on.
3. Paste the **API key** (optional for Ollama and other keyless servers).
4. Choose **Load models**. Enif asks the provider for its model list and shows a searchable checklist.
5. Tick the models you want to offer and choose **Add provider**.

Later, **Choose models** on the provider's card changes the selection (it reloads the list with the stored key), **Pause** takes the provider out of service without deleting it, and the trash button removes it. Presets that use a removed or paused provider fall back to their other targets.

### Names, addresses and keys

- **Name** becomes the prefix of the provider's models: `openrouter` offers `openrouter/<model id>`. Names use letters, digits, `-`, `_` and `.`, up to 48 characters, and must be unique (ignoring case). They cannot contain `/`.
- **API address** is the base URL including the version path. A provider without one (for example a hand-written `config.toml` entry without `base_url`) uses the official address for its kind: `https://api.openai.com/v1`, `https://api.anthropic.com/v1` or `https://generativelanguage.googleapis.com/v1beta`. Enif appends the endpoint itself:

  | API type | Requests go to | Key sent as |
  |---|---|---|
  | OpenAI-compatible | `<address>/chat/completions`, `/completions`, `/embeddings` | `Authorization: Bearer <key>` |
  | Anthropic Messages | `<address>/messages` (with `anthropic-version: 2023-06-01`) | `x-api-key: <key>` |
  | Gemini | `<address>/models/<model>:generateContent`, or `:streamGenerateContent?alt=sse` for streams | `x-goog-api-key: <key>` |

- **API key** is stored in `config.toml` (owner-only permissions on Linux) and never returned by the management API; the UI only shows whether a key is set (**No key** badge otherwise).
- **Extra headers** (`headers` in `config.toml`, for example attribution headers some gateways ask for) are sent with every request and model listing. They can only be set in the configuration file or through the API; the UI shows their names but never their values.

### Model discovery

**Load models** calls `GET <address>/models` with the key (15-second timeout):

- OpenAI-compatible providers return their full list. OpenRouter also reports prices (`pricing.prompt`, `pricing.completion`, `pricing.input_cache_read`) and context lengths, which Enif converts to US dollars per million tokens.
- Anthropic: up to 1,000 models (with context lengths when the API reports them).
- Gemini: up to 1,000 models; only models that support `generateContent` are listed, without the `models/` prefix.

Only ticked models appear in `/v1/models` and in the target suggestions of the Routing page.

### Calling provider models

Clients use `<provider>/<model id>` as the model name, for example `openrouter/meta-llama/llama-4-maverick` or `anthropic/claude-sonnet-4-5`. Everything after the first `/` is the provider's model id, so ids that contain slashes work.

Details of name resolution:

- The provider name before the first `/` is matched ignoring case; the model id after it must match a ticked model exactly.
- **A provider with ticked models serves only those models.** `openrouter/<model>` for a model that is not ticked is not a provider model; Enif then looks the whole name up as a local or cluster model, which usually ends in `404 model_not_found`. This keeps clients from running paid models you did not choose.
- **A provider with no models ticked passes any model through.** That suits Ollama or another self-hosted server whose models change often: every `<provider>/<model>` name is sent to it.
- If a local model has exactly the same id (for example a local model named `ollama/x`), the local model wins unless the provider lists that model.

If the part before the `/` matches no provider, the whole name is looked up as a local or cluster model.

### Prices and cost estimates

Each provider model can carry three prices in US dollars per million tokens: input, output and cached input. OpenRouter fills them in on discovery. For other providers, set them in `config.toml` (or through `PATCH /api/providers/<name>`); the Providers page shows prices but has no editor for them.

For every request to a priced model, Enif estimates:

```text
cost = ( (prompt tokens − cached tokens) × input price
       + cached tokens × cached price
       + completion tokens × output price ) / 1,000,000
```

A missing output or cached price falls back to the input price; without an input price no cost is recorded. Tokens written to a provider's prompt cache are counted at the input price, so for providers that charge extra for cache writes the estimate is a little low. Costs are recorded with each request and add up to **Estimated cost** on the Statistics page.

### Configuration example

```toml
[[providers]]
name = "openrouter"
kind = "open_ai"
base_url = "https://openrouter.ai/api/v1"
api_key = "sk-or-…"
enabled = true

[providers.headers]
"X-Title" = "Enif"

[[providers.models]]
id = "meta-llama/llama-4-maverick"
input_price_per_mtok = 0.15
output_price_per_mtok = 0.6
context_length = 1048576

[[providers]]
name = "anthropic"
kind = "anthropic"
base_url = "https://api.anthropic.com/v1"
api_key = "sk-ant-…"
enabled = true

[[providers.models]]
id = "claude-sonnet-4-5"
input_price_per_mtok = 3.0
output_price_per_mtok = 15.0
cached_price_per_mtok = 0.3
```

`kind` is `open_ai`, `anthropic` or `gemini`. The prices above are examples; use your provider's current prices.

## Protocol translation

Enif accepts requests in two protocols, OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`) and Anthropic Messages (`/v1/messages`), and can send them to targets that speak OpenAI, Anthropic or Gemini. Internally everything is converted to the OpenAI chat format; answers are converted back into the protocol the client used.

| Client sends | Target speaks | What happens |
|---|---|---|
| OpenAI | OpenAI (local models, workers, OpenAI-compatible providers) | Passed through; only `model` is replaced (and streamed chat requests ask for a final usage chunk). Streams pass through unchanged. |
| OpenAI | Anthropic | Request, response and stream are translated. |
| OpenAI | Gemini | Request, response and stream are translated. |
| Anthropic | OpenAI (local models, workers, OpenAI-compatible providers) | Translated to OpenAI and back. |
| Anthropic | Anthropic | Passed through unchanged except `model`, including all Anthropic-only fields. |
| Anthropic | Gemini | Translated to OpenAI, then to Gemini, and back. |

Anthropic and Gemini providers only take chat requests. `/v1/completions` and `/v1/embeddings` requests skip them (a preset moves on to its next target).

### What is translated

- **Messages and system prompts.** System and developer messages become Anthropic's `system` or Gemini's `systemInstruction`. Consecutive messages of the same role are merged where the target requires alternating roles.
- **Tools.** Tool definitions, tool calls and tool results map in both directions (OpenAI `tools`/`tool_calls`/`tool` messages, Anthropic `tool_use`/`tool_result`, Gemini `functionCall`/`functionResponse`), as does `tool_choice` (`auto`, `none`, `required`, or a specific tool). A tool result marked as an error in Anthropic format reaches OpenAI targets as text starting with `Error: `. Only text inside tool results is carried over.
- **Images.** OpenAI `image_url` parts and Anthropic `image` blocks convert into each other, as base64 data or as a URL; Gemini gets `inlineData` for data URLs and `fileData` for other URLs.
- **Reasoning.** OpenAI `reasoning_effort` becomes a thinking budget:

  | `reasoning_effort` | Anthropic `budget_tokens` | Gemini `thinkingBudget` |
  |---|---|---|
  | `low`, `minimal` | 1,024 | 1,024 |
  | `medium` | 4,096 | 8,192 |
  | `high` | 16,384 | 24,576 |

  For Anthropic, `max_tokens` is raised to at least the budget plus 1,024 so the answer has room, and `temperature`/`top_p` are dropped while thinking is on. In the other direction, Anthropic `thinking` with `type: "enabled"` becomes `reasoning_effort` (`low` up to 1,024 budget tokens, `medium` up to 4,096, `high` above; `medium` without a budget). Reasoning text in answers maps between OpenAI-style `reasoning_content` and Anthropic `thinking` blocks; Gemini thoughts become `reasoning_content`.
- **Limits and stops.** `max_tokens`/`max_completion_tokens`, `stop`/`stop_sequences`, `temperature` and `top_p` are mapped. Anthropic requires `max_tokens`; Enif sends 4,096 when the client gave none. Gemini additionally receives `seed` and JSON output settings (`response_format` of type `json_object` or `json_schema`).
- **Finish reasons** (`stop`, `length`, `tool_calls`, `content_filter`) map to and from Anthropic stop reasons and Gemini finish reasons.
- **Streaming.** Server-sent event streams are translated event by event: Anthropic's `message_start` / `content_block_*` / `message_delta` / `message_stop` sequence to OpenAI chunks ending with `[DONE]`, and back. For streamed OpenAI-protocol chat requests Enif asks upstream for a final usage chunk (`stream_options.include_usage`) so token counts are logged.
- **Usage and prompt caching.** Token usage is converted, including cache counts: Anthropic `cache_read_input_tokens` and `cache_creation_input_tokens`, Gemini `cachedContentTokenCount`, OpenAI `prompt_tokens_details.cached_tokens`, and llama.cpp's own report of reused prompt tokens. Cached tokens are recorded with each request and feed the Statistics page and cost estimates.
- **Errors** are returned in the client's protocol (OpenAI `error` object or Anthropic `type: "error"`).

Anthropic `cache_control` markers only reach Anthropic when an Anthropic-format client talks to an Anthropic provider (passthrough). Enif does not add cache markers when it translates from OpenAI format.

## Routing presets

A routing preset is a model name such as `coder` that clients put in the `model` field. Enif looks at the request, picks a list of targets, and sends the request to the first target that answers.

### Parts of a preset

| Field | Meaning |
|---|---|
| Model name | The name clients use. Letters, digits, `-`, `_`, `.`, up to 48 characters, unique ignoring case. |
| Description | Free text for your own notes. |
| Aliases | Other model names that land on this preset, with `*` wildcards. |
| Preset is active | Inactive presets are ignored completely. |
| Targets | Ordered fallback list: local model ids, cluster model ids, or `<provider>/<model>`. At least one is required. |
| Request settings | Optional request-time defaults or overrides: **Thinking effort** (`none`, `minimal`, `low`, `medium`, `high`), **Temp**, **Top-p**, **Max tokens**, and whether to only fill unset fields (**Default if unset**) or overwrite the client (**Override client**). |
| Rules | Optional conditions with their own target lists and/or request settings, checked in order. |

### How a request is resolved

1. **Preset lookup.** If the requested model name equals an active preset's name (ignoring case), that preset is used. Otherwise the aliases of active presets are checked, preset by preset in order; the first alias that matches wins. If nothing matches, the name is used as a single target.
2. **Rules.** The preset's rules are checked top to bottom. The first rule whose condition matches replaces the target list with its own targets (or inherits the preset's targets if the rule's target list is empty) and layers its request settings on top of the preset's settings. If no rule matches, the preset's targets and settings are used. When a matching rule supplies targets, that list is used *instead of* the default targets, not in front of them: repeat a fallback at the end of the rule's list if you want one.
3. **Targets.** Each target is tried in order. A `<provider>/<model>` name goes to the provider; anything else is resolved as a local or cluster model, including just-in-time loading and queueing (see [Scheduling](scheduling.md) and [Cluster](cluster.md)).

A target cannot be another preset; preset names in a target list are looked up as model names and fail.

### Aliases and wildcards

Aliases match the whole model name, ignoring case. `*` matches any text, including none. Examples:

| Alias | Matches | Does not match |
|---|---|---|
| `claude-*-haiku-*` | `claude-3-5-haiku-20241022` | `claude-sonnet-4` |
| `*sonnet*` | `claude-sonnet-4-5` | `claude-opus-4` |
| `gpt-4o` | `GPT-4o` | `gpt-4o-mini` |

Aliases let clients with hard-coded model names use your routing. A preset name or alias that equals a local model id takes precedence over that model.

### Rule conditions

| Condition (UI) | `type` in `config.toml` | Matches when |
|---|---|---|
| the prompt is long | `long_context` with `min_tokens` | The estimated prompt length is at least `min_tokens` tokens (UI default 32,000). |
| the request uses tools | `tools` | The request has a non-empty `tools` list. |
| the request has images | `images` | Any message contains an image part. |
| reasoning effort | `reasoning` (optional `effort`) | With no `effort` (*Any effort*), matches any `reasoning_effort` other than `"none"` (OpenAI) or `thinking` with `type: "enabled"` (Anthropic). With `effort = "none" \| "minimal" \| "low" \| "medium" \| "high"`, matches that specific level (`"none"` also matches requests with no reasoning set). |

Exact semantics:

- **Long prompt estimate.** Enif counts the characters (bytes of UTF-8 text) of all message contents, tool calls in earlier turns, and the `prompt`, `input` and `tools` fields, and divides by 4. Content parts that are not plain strings are counted as their JSON text, so base64 images count toward the estimate, and non-Latin text counts higher than its real token count. Treat `min_tokens` as a rough threshold and leave some margin below the context length of the default target.
- **Tools.** Anthropic tool definitions without an `input_schema` (built-in server tools) are not carried over and do not count.
- **Images.** Images inside Anthropic tool results are not carried over and do not count.
- **Reasoning.** With no `effort` filter, any `reasoning_effort` value counts except `"none"` and `null`. Setting `effort` lets a single preset route `low` to a fast model and `high` to a heavier reasoning model.
- **Request settings.** Configured `reasoning_effort`, `temperature`, `top_p` and `max_tokens` are applied to the normalized request before forwarding, so they work across local `llama-server` slots, OpenAI-compatible providers, Anthropic Messages (translated to `thinking` budgets) and Gemini (`thinkingConfig`). By default (`override_client = false`) they only fill fields the client left out; set `override_client = true` to enforce them over client values.

Rules are checked on the request as Enif sees it in OpenAI format, so they behave the same for OpenAI and Anthropic clients.

### Failover between targets

A target is skipped, and the next one tried, when:

- the model is unknown, not loaded with load-on-request off, failed to load, or the queue is full or timed out;
- the provider or worker cannot be reached;
- the target answers with `401`, `403`, `404`, `408`, `429` or any `5xx` status;
- an Anthropic or Gemini provider gets a non-chat request.

Any other error, for example `400` for an invalid request, is returned to the client immediately, because the next target would reject it too. When the last target fails, the client gets that target's error.

The decision is made when the target's response starts. Once a stream has started, a failure halfway through is not retried on the next target.

### Example: a `coder` preset

A coding preset that uses a local model, falls back to a cloud model when the local one is unavailable, and sends very long prompts to a long-context variant first:

```toml
[[presets]]
name = "coder"
description = "Local coder first, cloud fallback"
aliases = ["claude-*"]
targets = ["qwen3-coder-30b-a3b", "openrouter/qwen/qwen3-coder"]
enabled = true

[[presets.rules]]
when = { type = "long_context", min_tokens = 60000 }
targets = ["qwen3-coder-30b-a3b-128k", "openrouter/qwen/qwen3-coder"]
```

- A normal request runs on the local `qwen3-coder-30b-a3b`. If that model fails to load, its queue is full, or it errors, the request goes to OpenRouter.
- A prompt estimated at 60,000 tokens or more goes to a long-context variant of the same model file (see [Models](models.md) for variants), with the same cloud fallback.
- Clients that ask for any `claude-…` model name, such as a coding agent with fixed model names, land on this preset too.

The same preset in the UI: **Routing → Add preset**, model name `coder`, aliases `claude-*`, two targets, and a rule **When the prompt is long**, `60000` **tokens or more**, with its two targets. **Save changes** stores all presets at once.

Other useful patterns:

- A `vision` rule (**the request has images**) that sends image requests to a model with a projector, while text goes to a faster text-only model.
- A `small` preset with alias `claude-*-haiku-*` pointing at a small local model, for agents that send quick background requests to a fixed small-model name.

### Presets in `/v1/models` and statistics

Active presets are listed in `/v1/models` with their default targets:

```json
{
  "id": "coder",
  "object": "model",
  "owned_by": "enif",
  "enif_state": "preset",
  "enif_targets": ["qwen3-coder-30b-a3b", "openrouter/qwen/qwen3-coder"]
}
```

Ticked models of enabled providers are listed as `<provider>/<model>` with `"owned_by"` set to the provider name and `"enif_state": "provider"`.

In the request log, **Model** shows the target that actually answered (for example `openrouter/qwen/qwen3-coder`), and the preset the client asked for is recorded with it. The Statistics page breaks requests down **By routing preset**, **By model**, and **By server** (this server, each cluster node, each provider), with estimated cost for priced provider models.

## Security notes

- Anyone who may call `/v1` can use every enabled provider. For a provider with ticked models that means only those models; a provider with no models ticked passes any model name through, so tick models for every paid provider. Provider usage is billed to your account. Require API keys for `/v1` (see [Security](security.md)) and pause providers you do not want to offer.
- Provider keys are stored in `config.toml`. Protect that file and its backups like the keys themselves.
- Requests to providers leave your network. Do not route confidential prompts to a provider whose terms you have not accepted for that data.
