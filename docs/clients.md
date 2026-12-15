# Connecting clients

This page shows how to point applications at Enif: the base URLs and keys, ready-to-use examples for curl, the OpenAI and Anthropic SDKs, LangChain, Open WebUI and coding agents, and how to pick model names, stream, embed text, send images and get good prompt cache hit rates. Read it when you connect a new application or when a client is slower than expected.

The **Connect** card on the **Local Server** page shows copy-ready curl, Python and Open WebUI snippets with your server's address and a loaded model filled in.

## Base URLs and endpoints

Enif listens on port `1234` by default. Replace `<enif-host>` with the server's name or address, or with your reverse proxy's HTTPS address (see [Security](security.md)).

| Client type | Base URL |
|---|---|
| OpenAI-compatible clients | `http://<enif-host>:1234/v1` |
| Anthropic-compatible clients | `http://<enif-host>:1234` (the client adds `/v1/messages`) |

| Endpoint | Protocol | Notes |
|---|---|---|
| `GET /v1/models` | OpenAI | Models, routing presets and provider models clients can use |
| `POST /v1/chat/completions` | OpenAI | Chat, streaming, tools, images |
| `POST /v1/completions` | OpenAI | Plain text completion |
| `POST /v1/embeddings` | OpenAI | Embeddings |
| `POST /v1/rerank` | OpenAI / Cohere | Document reranking (also `/v1/reranking`) |
| `POST /v1/audio/transcriptions` | OpenAI | Speech-to-text (`whisper.cpp` `whisper-server` or provider) |
| `POST /v1/audio/translations` | OpenAI | Audio translation to English (`whisper-server` or provider) |
| `POST /v1/audio/speech` | OpenAI | Text-to-speech (llama.cpp TTS model or provider), see [Voice in Open WebUI](#voice-speech-to-text-and-text-to-speech) |
| `GET /v1/realtime` | OpenAI | Realtime voice calls over WebSocket, see [Realtime voice calls](#realtime-voice-calls) |
| `POST /v1/images/generations` | OpenAI | Image generation (`stable-diffusion.cpp` `sd-server` or provider) |
| `POST /v1/images/edits` | OpenAI | Image editing (`sd-server` or provider) |
| `POST /v1/responses` | OpenAI | Basic compatibility only, see [Responses API](#responses-api) |
| `POST /v1/messages` | Anthropic | Messages API with streaming, tools and images, for every target |
| `POST /v1/messages/count_tokens` | Anthropic | Token estimate |

Browser-based clients served from another address need **Allow browser apps on other origins (CORS)** (Settings → Gateway, on by default). CORS applies to `/v1` only.

## API keys

Whether `/v1` needs a key depends on the server's settings:

- `/v1` is **open** until an admin turns on **Require an API key for /v1** (Settings → API access) or creates the first *Inference only* key.
- Once it is protected, every request needs a valid key.

Create a key under **Users & API keys** (or `enif apikey create my-app` on the server, which creates an *Inference only* key by default). Send it either way:

```text
Authorization: Bearer enif_…
x-api-key: enif_…
```

| Key scope | `/v1` inference | Management API |
|---|---|---|
| Inference only | Yes | No |
| Viewer | Only while `/v1` is open (`403` once it is protected) | Read-only |
| Operator | Yes | Yes, operator actions |
| Admin | Yes | Yes, everything |

A key created by a user never grants more than that user's current role.

**Placeholder keys are fine on an open server.** Many SDKs refuse to start without a key. While `/v1` is open, Enif serves a request with a key it does not know (such as `sk-none` or `not-needed`) like a request without a key. Once `/v1` is protected, an unknown key gets `401 Invalid or missing API key`, so give each client a real *Inference only* key before you protect the server.

Give each application its own key. The Statistics page groups requests by client: the account name, `key:<name>` for API keys, or the client's IP address for requests without a key.

## Choosing a model name

The `model` field accepts:

| Name | Example | Resolves to |
|---|---|---|
| A model id | `qwen3-30b-a3b-instruct-q4_k_m` | A local model, or a model on a cluster worker; loads on demand |
| A display name | `Qwen3 30B A3B` | The same, ignoring case |
| A unique part of an id | `qwen3-30b` | The only model whose id contains it; fails if several do |
| A routing preset | `coder` | The preset's targets (see [Providers and routing](providers-and-routing.md)) |
| A preset alias | `claude-sonnet-4-5` (with alias `claude-*`) | The preset |
| A provider model | `openrouter/meta-llama/llama-4-maverick` | An external provider |
| Empty or `default` | | The most recently used compatible, ready local model. [Background loads](scheduling.md#automatic-scheduling) are excluded until explicitly requested. |

List what the server offers:

```bash
curl http://<enif-host>:1234/v1/models -H "Authorization: Bearer $ENIF_API_KEY"
```

Each entry carries an `enif_state`: `loaded`, `available_jit` (loads on the first request), `cluster` (on a worker), `preset`, or `provider`.

Prefer exact ids or presets in configuration files. A partial name that matches one model today can become ambiguous when you download a second similar model. Presets are the most stable choice: you can change the model behind `coder` without touching any client.

The first request for an unloaded model waits while it loads, which can take from seconds to minutes for large models. Set the client's request timeout accordingly. See [Scheduling and queueing](scheduling.md).

## curl

Chat completion:

```bash
curl http://<enif-host>:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $ENIF_API_KEY" \
  -d '{
    "model": "qwen3-30b-a3b",
    "messages": [
      {"role": "system", "content": "You are a concise assistant."},
      {"role": "user", "content": "Explain a KV cache in two sentences."}
    ]
  }'
```

Anthropic Messages format, streamed:

```bash
curl http://<enif-host>:1234/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: $ENIF_API_KEY" \
  -d '{
    "model": "coder",
    "max_tokens": 512,
    "stream": true,
    "messages": [{"role": "user", "content": "Write a haiku about GPUs."}]
  }'
```

## OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://<enif-host>:1234/v1", api_key="enif_…")

reply = client.chat.completions.create(
    model="qwen3-30b-a3b",
    messages=[{"role": "user", "content": "Hello"}],
)
print(reply.choices[0].message.content)
```

Streaming:

```python
stream = client.chat.completions.create(
    model="qwen3-30b-a3b",
    messages=[{"role": "user", "content": "Count to five."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

The `if chunk.choices` check matters: see [Streaming](#streaming).

## OpenAI JavaScript SDK

```javascript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://<enif-host>:1234/v1",
  apiKey: process.env.ENIF_API_KEY,
});

const reply = await client.chat.completions.create({
  model: "qwen3-30b-a3b",
  messages: [{ role: "user", content: "Hello" }],
});
console.log(reply.choices[0].message.content);
```

## Anthropic Python SDK

```python
import anthropic

client = anthropic.Anthropic(base_url="http://<enif-host>:1234", api_key="enif_…")

message = client.messages.create(
    model="coder",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello"}],
)
print(message.content[0].text)
```

The SDK sends the key as `x-api-key`, which Enif accepts. Any target works behind `/v1/messages`: local models, cluster workers and every provider type; Enif translates the request and the answer.

## LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://<enif-host>:1234/v1",
    api_key="enif_…",
    model="coder",
)
print(llm.invoke("Hello").content)
```

Other frameworks with an "OpenAI-compatible" option work the same way: set the base URL to `…/v1`, the key, and a model name from `/v1/models`.

## Open WebUI

In Open WebUI, go to **Admin Settings → Connections → OpenAI API** and add a connection:

- **API Base URL:** `http://<enif-host>:1234/v1`
- **API Key:** an Enif key with the *Inference only* scope

Open WebUI lists what `/v1/models` returns: every library model (when load-on-request is on), cluster models, presets and provider models. Picking an unloaded model loads it on the first message, and parallel chats with different models are queued and swapped automatically.

### Voice: speech-to-text and text-to-speech

Open WebUI's voice input and read-aloud (and voice calls) can use Enif too. Under **Admin Settings → Audio**:

| Setting | Value |
|---|---|
| Speech-to-Text Engine | **OpenAI** |
| API Base URL / API Key | `http://<enif-host>:1234/v1` and an *Inference only* key |
| Request Format | **Multipart Upload** |
| STT Model | the id of a Whisper model from `/v1/models`, for example `whisper-large-v3` |
| Text-to-Speech Engine | **OpenAI** |
| API Base URL / API Key | the same as above |
| TTS Model | the id of a [text-to-speech model](models.md#text-to-speech-models), for example `ZONOS3-Mini-Q8_0` |
| TTS Voice | leave the default (`alloy`) to let Enif pick the model's voice for each reply's language, or enter one of the model's voice names to always use that voice |
| Response Splitting | **Punctuation**: one short request per sentence, so speech starts sooner |

Open WebUI's server, not your browser, calls these URLs. If it runs in Docker, `<enif-host>` must resolve inside the container; a connection error with no request in Enif's request log means Open WebUI cannot reach Enif.

### Realtime voice calls

Open WebUI's **Realtime** call mode streams the call over [`/v1/realtime`](api.md#get-v1realtime-websocket). Enif detects when you speak and stop, transcribes each turn with a Whisper model, hands your words to the chat model of the conversation (with its tools and knowledge) and speaks the answer sentence by sentence with a text-to-speech model. Under **Admin Settings → Audio → Voice calls**:

| Setting | Value |
|---|---|
| Call mode | **Realtime** |
| Provider | **OpenAI / compatible** |
| API Base URL / API Key | `http://<enif-host>:1234/v1` and an *Inference only* key |
| Voice Model | the id of a [text-to-speech model](models.md#text-to-speech-models), for example `ZONOS3-Mini-Q8_0` |
| Voice | one of the model's voices, for example `Liesel_de_F_1`, or `alloy` to let Enif pick the voice for each answer's language |
| Input Transcription Model | the id of a Whisper model, for example `whisper-large-v3-turbo` |
| Input Parameters | leave empty, or see below |
| Prompt Template | not used: Enif has no voice language model, every turn goes to the chat model |

Differences from OpenAI's own voice models:

- **Every turn is answered by the chat model.** There is no separate small talk, so the reply time is the chat model's time to the first sentence plus about one second for transcription and speech.
- **Interrupting:** speak while Enif talks, and it stops as soon as your words are transcribed.
- **Pauses:** a turn ends after 500 ms of silence. For a longer pause, set **Input Parameters** to `{"turn_detection": {"type": "server_vad", "silence_duration_ms": 800}}`. To fix the language Whisper listens for, use `{"transcription": {"model": "whisper-large-v3-turbo", "language": "de"}}`. Open WebUI replaces these objects as a whole, so always include `type` and `model`.

## Coding agents that speak the Anthropic API

Agents built on the Anthropic Messages API, such as Claude Code, can use Enif directly. Point the agent at Enif, give it an *Inference only* key, and name a routing preset as the model:

```bash
export ANTHROPIC_BASE_URL=http://<enif-host>:1234
export ANTHROPIC_AUTH_TOKEN=<enif inference key>
export ANTHROPIC_MODEL=coder
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
```

**Why `CLAUDE_CODE_ATTRIBUTION_HEADER=0` matters.** Without it, Claude Code puts a value at the very start of the system prompt that changes with every request. A prompt cache can only reuse text up to the first difference, so with the start changing every time, nothing matches: every turn reprocesses the entire conversation, including the long system prompt and tool definitions. On a local GPU that means many seconds of prompt processing per turn instead of a fraction of a second. In a cluster, the changing system prompt also changes the conversation key, so follow-up turns lose their [affinity](cluster.md#conversation-affinity) to the server that holds the cache. The Statistics page flags such clients (see [The low-cache flag](#the-low-cache-flag)).

Tips for agents:

- Use a routing preset rather than a model id, so you can switch the model behind it without reconfiguring every developer machine.
- Agents may also send requests for fixed model names of their own (for example a small model for quick background tasks). Add aliases such as `claude-*-haiku-*` to a preset with a small local model, or `claude-*` to catch everything. Unmatched names fail with `404`.
- Agents send large tool definitions and long conversations. Use a model with enough context, and consider a `long_context` rule in the preset.
- `/v1/messages/count_tokens` returns an estimate (about four characters per token), which agents use to decide when to compact the conversation. It does not call the model.

Other OpenAI-compatible tools (editor extensions, command-line chat tools, agent frameworks) need the same three values: base URL `http://<enif-host>:1234/v1`, an API key, and a model name.

## Streaming

Set `"stream": true` to receive server-sent events.

- OpenAI-format streams are standard `chat.completion.chunk` events ending with `data: [DONE]`.
- For streamed chat completions, Enif asks the model for a final usage chunk (`stream_options.include_usage`) unless the request sets `stream_options` itself, so you usually receive one even if you did not ask for it. That last chunk has an empty `choices` list and a `usage` object; clients must not assume every chunk has `choices[0]`.
- Anthropic-format streams follow the Messages event sequence (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`), with token usage in `message_delta`.
- If the client disconnects, Enif stops reading from the model and frees the model for the next request.

Long cold loads happen before the first byte of the stream, so a client with a short "time to first byte" timeout can give up while the model is loading.

## Embeddings

```bash
curl http://<enif-host>:1234/v1/embeddings \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $ENIF_API_KEY" \
  -d '{"model": "nomic-embed-text-v1.5", "input": ["first text", "second text"]}'
```

```python
result = client.embeddings.create(model="nomic-embed-text-v1.5", input=["first text", "second text"])
vectors = [d.embedding for d in result.data]
```

The model must run with embeddings enabled. Enif turns this on automatically for models whose GGUF file marks them as embedding models; for other models, enable **Embeddings** in the model's load preset (see [Load presets](presets.md)). Embedding requests can also go to OpenAI-compatible providers, but not to Anthropic or Gemini providers.

## Vision input

Send images as `image_url` content parts. Base64 data URLs work with every target:

```bash
IMG=$(base64 -w0 photo.jpg)
curl http://<enif-host>:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $ENIF_API_KEY" \
  -d '{
    "model": "gemma-3-27b",
    "messages": [{"role": "user", "content": [
      {"type": "text", "text": "What is in this picture?"},
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}}
    ]}]
  }'
```

A local model needs a projector file (`mmproj*.gguf`) to understand images; see [Models](models.md). Anthropic-format `image` blocks are converted for local models and other providers too. A routing preset can send image requests to a vision model with an `images` rule.

## Responses API

`POST /v1/responses` is a small compatibility layer on top of chat completions, for clients that only speak this endpoint. It supports `instructions`, `input` (a string, or a list of items with `role` and `content`), `temperature` and `max_output_tokens`, and returns the answer text as `output_text`. It does not stream and does not support tools. Use `/v1/chat/completions` or `/v1/messages` when you can.

## Errors

Errors come back in the client's protocol: an OpenAI `error` object (`message`, `type`, `code`) or an Anthropic `type: "error"` body.

| Status | Typical cause |
|---|---|
| `401` | Missing, unknown or revoked key (only once `/v1` is protected) |
| `403` | The key's scope may not run inference (Viewer key, only once `/v1` is protected) |
| `404` | Unknown model name, or not loaded with load-on-request off |
| `429` | Too many requests waiting for a model swap |
| `502` | A cluster worker or provider could not be reached |
| `503` | Timed out waiting for a model load, the model failed to load, or no model is loaded for an empty model name |

`429` and `503` are temporary. Enif sends `Retry-After: 5` with the ones it produces itself, which many SDKs honour when they retry.

See [Scheduling and queueing](scheduling.md#what-clients-see) and [Troubleshooting](troubleshooting.md).

## Prompt caching tips

Local models keep the processed prompt of recent requests in memory (the prompt cache, or KV cache). A follow-up request that starts with exactly the same text only processes what is new, which is the difference between a turn starting instantly and a turn spending many seconds re-reading a long conversation. Cloud providers offer similar prompt caching. To benefit:

- **Keep the start of the prompt stable.** The cache can only be reused up to the first character that differs. Put fixed content first (system prompt, tool definitions, reference documents) and changing content last.
- **No changing values at the top.** Timestamps, request ids, random greetings or counters in the system prompt defeat the cache on every request. Put them in the latest user message if you need them.
- **Append, do not rewrite.** Send the conversation history unchanged and add the new turn at the end. Editing or summarizing earlier turns forces a reprocess from the edit onward. (**Reuse after edits** in the load preset softens this for some models; see [Load presets](presets.md).)
- **Keep tool definitions identical and in the same order** between requests.
- **Stay on one model name.** Each model, and each server in a cluster, has its own cache.
- **Limit parallel conversations per model** to its slot count if you can; more concurrent conversations push each other's caches out of the GPU (see [Prompt cache reuse](scheduling.md#prompt-cache-reuse-on-one-server)).

Enif records for every request how many prompt tokens were served from the cache (`cached_tokens` in the request log entries of the management API) and adds them up on the Statistics page.

### The low-cache flag

The **Statistics** page shows the share of prompt tokens served from a cache (**Prompt cache hits**) overall and per client in the **By client** table. A client whose hit rate stays below 10% over at least 20 requests in the selected time range is highlighted in amber; hovering the value explains the likely cause: the client changes the start of its prompt on every request. For Claude Code, the fix is `CLAUDE_CODE_ATTRIBUTION_HEADER=0`. For your own applications, look for a value at the start of the system prompt that changes between requests.

Clients that only send short, unrelated one-off prompts naturally have low hit rates; the flag matters for chat and agent clients that send growing conversations.
