# Enif documentation

Enif runs llama.cpp models on your own hardware and serves them through an OpenAI- and Anthropic-compatible API, with a web UI for managing models, GPUs, users and statistics. It works on a single PC (desktop app) and as a team server, alone or as a cluster of GPU servers.

New here? Start with [Getting started](getting-started.md), then read [Concepts](concepts.md).

## Guides

| Page | Read it when you want to… |
|---|---|
| [Getting started](getting-started.md) | install Enif and get a first answer from a local model |
| [Concepts](concepts.md) | understand how the pieces fit together and the terms these docs use |
| [Installation](installation.md) | install, update or remove Enif on Windows, macOS, Linux or Docker, and manage the llama.cpp runtime |
| [Models](models.md) | download, import and organize GGUF models, use vision models, MTP drafts and variants |
| [Load presets](presets.md) | set context length, KV cache, GPU layers and every other launch option, understand memory planning, and auto-tune |
| [Large MoE models](moe.md) | run mixture-of-experts models that are larger than your GPU memory |
| [Scheduling](scheduling.md) | understand loading on demand, the queue, model swaps and limits |
| [Connecting clients](clients.md) | connect SDKs, Open WebUI, LangChain or coding agents such as Claude Code |
| [Providers and routing](providers-and-routing.md) | use cloud APIs next to local models and define model names with fallbacks |
| [Cluster](cluster.md) | spread requests over several GPU servers |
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
| [Specification](SPEC.md) | the original product specification |
| [Changelog](../CHANGELOG.md) | what changed in each release |
