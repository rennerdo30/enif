# Enif documentation

Enif serves models from your own hardware. A shared scheduler manages language models, embeddings, rerankers and text-to-speech (`llama.cpp`), native Apple Silicon MLX models (`mlx_lm.server`), speech recognition (`whisper.cpp` and ONNX Parakeet-TDT), speech synthesis (ONNX Kokoro-82M and tiny-voca) and image generation (`stable-diffusion.cpp`). Clients use one gateway. You can manage the server from the desktop, a browser or the CLI.

- **First model** — [Install Enif and make a request](getting-started.md), then [connect a client](clients.md).
- **Shared GPU** — Pin Whisper in [Presets](presets.md) and [let Enif manage the remaining memory](scheduling.md#automatic-scheduling). Inspect placement on the [dashboard](web-ui.md#local-server).
- **Headless host** — Choose [Linux or Docker](installation.md), set up [accounts and access](security.md) and [back up the server](operations.md#backups).
- **Several servers** — [Route requests across workers](cluster.md) and, if needed, [copy selected model files](cluster.md#automatic-model-copies).

## Guides

| Page | Read it when you want to… |
|---|---|
| [Getting started](getting-started.md) | install Enif and get a first answer from a local model |
| [Concepts](concepts.md) | understand how the pieces fit together and the terms these docs use |
| [Installation](installation.md) | install, update or remove Enif on Windows, macOS, Linux or Docker, and manage the llama.cpp runtime |
| [Models](models.md) | discover, download, quantize, convert (GGUF/MLX), import and organize local models, vision projectors, MTP drafts and variants |
| [Load presets](presets.md) | set context length, KV cache, GPU layers and every other launch option, understand memory planning, and auto-tune |
| [Large MoE models](moe.md) | run mixture-of-experts models that are larger than your GPU memory |
| [Scheduling](scheduling.md) | manage placement, recovery, predictive loading, inference checks and queue limits |
| [Connecting clients](clients.md) | connect SDKs, Open WebUI, LangChain or coding agents such as Claude Code |
| [Providers and routing](providers-and-routing.md) | use cloud APIs next to local models and define model names with fallbacks |
| [Cluster](cluster.md) | route requests and copy selected models between GPU servers |
| [Cloud deployment](cloud-deployment.md) | deploy Enif on RunPod, Vast.ai, Modal, Lambda Labs, and multi-pod clusters |
| [Security](security.md) | set up accounts, roles, API keys, single sign-on and HTTPS |
| [Operations](operations.md) | find files and logs, run the service, monitor, back up and upgrade |
| [Web UI](web-ui.md) | find your way around the browser interface |
| [Desktop app](desktop.md) | use Enif on your own PC |
| [Troubleshooting](troubleshooting.md) | fix a problem |

## Reference

| Page | Contents |
|---|---|
| [CLI](cli.md) | every `enif` command and flag |
| [Configuration](configuration.md) | every field of `config.toml` |
| [HTTP API](api.md) | `/v1` inference, `/enif` control and `/api` management endpoints |

## For contributors

| Page | Contents |
|---|---|
| [Development](development.md) | building from source, architecture, tests, CI and releases |
| [Website](../website/README.md) | publish the static site and configure its custom domain |
| [Specification](SPEC.md) | the original product specification |
| [Changelog](../CHANGELOG.md) | what changed in each release |
