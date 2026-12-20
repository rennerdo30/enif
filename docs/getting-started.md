# Getting started

This page takes you from nothing to a first answer from a local model in about ten minutes. It covers the two common setups: Enif on your own PC (desktop app) and Enif as a server for a team (headless, with a browser UI). Details for every step are linked; you do not need them for the first run.

## What you need

- A PC or server with Windows 10/11, macOS on Apple Silicon, or 64-bit Linux.
- Ideally a GPU: NVIDIA (CUDA), AMD or Intel (Vulkan, ROCm on Linux), or Apple Silicon (Metal). Enif also runs on the CPU, just slower.
- Disk space for models: a small model is 2–5 GB, large ones 20–100 GB or more.

Enif chooses the right llama.cpp build for your hardware itself. Run `enif hw` at any time to see what it detected.

## Option A: on your own PC (desktop app)

1. **Install.** Download the package for your system from the GitHub releases page and install it: `enif-<version>-setup.exe` on Windows, the `macos-aarch64` archive on macOS, the `linux-x86_64` archive on Linux desktops. See [Installation](installation.md) if you want to know exactly what goes where.
2. **Start Enif.** On first start the app offers to install the llama.cpp runtime. Accept it; it downloads the build for your GPU (a few hundred MB) and checks that it starts.
3. **Get a model.** Open **Models → Discover**, browse the hardware-aware recommendations or sort GGUF/Safetensors repositories by trending, downloads, likes, last modified, newest or file size, and download a quantization. The fit badge tells you whether it fits in your GPU memory; `Q4_K_M` is a good default. You can also quantize local GGUFs or convert Safetensors checkpoints to GGUF or Apple Silicon MLX in **Models → Convert**.
4. **Load and chat.** Select the model and load it, then try it in the **Playground**.

The app also serves the web UI and the API on `http://127.0.0.1:1234`, so other tools on the same PC can use your models right away (see [Connect a client](#connect-a-client)). More about the app: [Desktop app](desktop.md).

## Option B: as a server (Linux)

1. **Install** with the one-line installer. It creates an `enif` system user, installs to `/opt/enif`, installs the llama.cpp runtime and starts a systemd service on port 1234:

   ```bash
   curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sudo sh -s -- --system
   ```

   Prefer containers? See [Docker](installation.md#docker). Not on Linux? Run `enif serve` from any package; see [Installation](installation.md).

2. **Create the admin account.** Open `http://<enif-host>:1234/` in a browser. The first visit asks for an admin user name and password. From a remote browser it also asks for the one-time setup token that the server printed to its log:

   ```bash
   sudo journalctl -u enif | grep -i "setup token"
   ```

3. **Get a model.** In the web UI open **Models → Discover**, search and download. On the server itself you can also use the CLI:

   ```bash
   enif search qwen3
   enif pull bartowski/Qwen_Qwen3-8B-GGUF --quant Q4_K_M
   ```

4. **Create an API key for your clients.** Open **Users & API keys** and create a key with the *Inference only* scope. By default `/v1` is open while no inference keys exist; see [Security](security.md) for how to require keys.

Models load on demand: the first request for a model loads it, and Enif swaps models automatically when GPU memory runs out. See [Scheduling](scheduling.md).

## Connect a client

Every OpenAI-compatible tool works with Enif. Use the server address plus `/v1` as the base URL and the model's id (or a unique part of it) as the model name:

```bash
curl http://127.0.0.1:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <your inference key>" \
  -d '{"model": "Qwen3-8B-Q4_K_M", "messages": [{"role": "user", "content": "Hello"}]}'
```

While `/v1` is open you can leave out the `Authorization` header; a placeholder key (for clients that insist on one) is accepted too. Once `/v1` is protected, a real key is required.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="<your inference key>")
reply = client.chat.completions.create(
    model="Qwen3-8B-Q4_K_M",
    messages=[{"role": "user", "content": "Hello"}],
)
print(reply.choices[0].message.content)
```

The **Connect** card on the Local Server page shows these snippets with your real address. Open WebUI, LangChain, coding agents that speak the Anthropic API (such as Claude Code) and others are covered in [Connecting clients](clients.md).

## Make it faster

Once a model works, these are the usual next steps:

- **Tune the load preset.** Context length, KV cache type and GPU layers decide how much memory a model takes. See [Load presets](presets.md).
- **Let Enif measure.** **Auto-tune** in the preset studio (or `enif tune <model>`) tries several settings and shows which is fastest on your hardware. See [Auto-tune](presets.md#auto-tune).
- **Run models larger than your GPU.** Mixture-of-experts models can keep their experts in system RAM. See [Large MoE models](moe.md).
- **Keep prompts cacheable.** Follow-up turns are fast when the start of the prompt stays the same. See [Connecting clients](clients.md).

## Where to go next

- [Concepts](concepts.md): how Enif fits together, in one page.
- [Cloud deployment](cloud-deployment.md): RunPod, Vast.ai, Modal, Lambda Labs and multi-pod clusters.
- [Web UI](web-ui.md): a tour of every page.
- [Troubleshooting](troubleshooting.md): when something does not work.
