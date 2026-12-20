# Model library

Enif serves GGUF models (`llama.cpp`), native Apple Silicon MLX directories (`mlx_lm.server`), Whisper GGML `.bin` models (`whisper.cpp`), Stable Diffusion checkpoints (`stable-diffusion.cpp`) and supported ONNX speech/transcription models (managed ONNX Runtime). This page explains where Enif looks for model files, how it turns files into models with ids, how to download models from Hugging Face or import files you already have, what Enif reads from each file, and how vision projectors, MTP drafts, variants and embedding models work.

## Model folders

Enif scans one main models folder and any number of additional folders.

| Setting | `config.toml` | Default |
|---|---|---|
| Models folder | `models_dir` | `models` in the data directory |
| Additional model folders | `extra_model_dirs` | none |

The data directory is `ENIF_HOME` when that environment variable is set (system installs and the Docker image use `/var/lib/enif`), otherwise the per-user data folder of your OS:

| OS | Default models folder |
|---|---|
| Linux | `~/.local/share/enif/models` |
| Windows | `%LOCALAPPDATA%\rennerdo30\enif\data\models` |
| macOS | `~/Library/Application Support/dev.rennerdo30.enif/models` |

Change the folders in the web UI under **Settings → Storage** (*Models folder*, *Additional model folders*, separated by commas) or in `config.toml`:

```toml
models_dir = "/srv/enif/models"
extra_model_dirs = ["/mnt/nvme/gguf", "/mnt/archive/gguf"]
```

The desktop app has **Add folder** on its Models page. Downloads always go into the main models folder. Additional folders are useful for an existing collection of GGUF files that other tools also use; Enif only reads them.

Enif scans the folders at startup and again when:

- you click **Rescan** (web UI, desktop app) or call `POST /api/models/rescan`,
- a download finishes,
- the folder settings change, a model is imported, or a variant is added or removed,
- `enif pull` finishes on the same machine as a running server (it asks the server to rescan).

## How files become models

Enif walks every model folder recursively, up to six folders deep, following symbolic links, and collects files ending in `.gguf` (any case), Apple Silicon MLX model directories (`config.json` + MLX-quantized `.safetensors`, kept distinct from Stable Diffusion checkpoints), Whisper GGML `.bin` files, Stable Diffusion `.safetensors` / `.ckpt` files and ONNX speech/transcription models (`.onnx` with a `.json` description next to it, see [ONNX speech & audio models](#onnx-speech--audio-models-managed-onnx-runtime)).

### Auxiliary files are not models

These files are skipped as models and used as helpers instead:

| File name contains or matches | Used as |
|---|---|
| `mmproj` | [Vision projector](#vision-projectors-mmproj) |
| `mtp` patterns (see below) | [MTP draft](#mtp-draft-models) |
| `imatrix` | ignored (importance matrix for quantizing) |
| starts with `vocab-` / `vocab_`, ends with `-vocab` / `_vocab` | ignored (vocabulary-only file) |

### Split (sharded) files

Large models are often published as several shards named `<name>-00001-of-00003.gguf`, `<name>-00002-of-00003.gguf` and so on. Enif groups shards in the same folder with the same base name into one model. The suffix must be exactly `-NNNNN-of-NNNNN` with five digits each. The model's size is the sum of all shards, and llama.cpp is started with the first shard (it finds the rest itself).

Enif reads metadata from the first shard only. Because that shard's tensor table lists only its own part of the model, memory planning for sharded models is less exact than for single files (see [How the estimate works](presets.md#how-the-estimate-works)).

### Model ids

The **model id** is the name clients put in the `model` field of API requests, and the key for the model's preset.

- If the file is at least two folders below a model folder, the id is `<first folder>/<second folder>/<base name>`.
- Otherwise the id is the base name.

The base name is the file name without `.gguf` and without the shard suffix. Hugging Face downloads land in `<models folder>/<org>/<repo>/`, so they get ids like `bartowski/Qwen2.5-Coder-14B-Instruct-GGUF/Qwen2.5-Coder-14B-Instruct-Q4_K_M`.

| File (below a models folder) | Model id |
|---|---|
| `Mistral-7B-Instruct-Q4_K_M.gguf` | `Mistral-7B-Instruct-Q4_K_M` |
| `imported/Mistral-7B-Instruct-Q4_K_M.gguf` | `Mistral-7B-Instruct-Q4_K_M` |
| `unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q4_K_M.gguf` | `unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q4_K_M` |
| `unsloth/Qwen3-30B-A3B-GGUF/UD-Q8_K_XL/Qwen3-30B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | `unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-UD-Q8_K_XL` |

Clients do not have to type the full id. Enif matches a requested name in this order: exact id, id ignoring case, display name ignoring case, and finally a part of the id, but only when exactly one model contains it. Keep base names unique across your folders: two files with the same base name directly in two different model folders get the same id.

Moving or renaming a file changes its id, and the per-model preset stored under the old id no longer applies.

### Display names

The display name is the model's `general.name` from the GGUF header, or the base name when the header has none. Different quantizations of one model often share the same `general.name`, so several library rows can show the same name; the id below it is always unique.

### Quantization labels

The quantization label (`Q4_K_M`, `IQ4_XS`, `BF16`, ...) comes from the header's `general.file_type` first. Only when the header has none does Enif take it from the file name (for example `Q4_K_XL`, `Q6_K_L`). Files from quantizers with their own naming schemes can therefore show the base llama.cpp type in the library even if the file name says something else.

## What Enif reads from a GGUF file

Enif parses the header of every model (GGUF versions 2 and 3) without loading the weights:

| Information | Source | Used for |
|---|---|---|
| Architecture | `general.architecture` | Library column, embedding and vision detection |
| Name | `general.name` | Display name |
| Quantization | `general.file_type`, else file name | Library column |
| Parameter count | `general.parameter_count`, else the sum of the tensor table (single files), else an estimate from the layer sizes | Library column |
| Layers, embedding size, attention heads, KV heads, key/value length | `<arch>.block_count`, `.embedding_length`, `.attention.*` | KV cache estimate, layer limits in the studio |
| Trained context length | `<arch>.context_length` | Warning when the preset's context is longer |
| Sliding window, hybrid layout, MLA rank | `.attention.sliding_window(_pattern)`, `.full_attention_interval`, `.attention.kv_lora_rank` | KV cache estimate, automatic cache checkpoints |
| Experts (total and active per token), expert feed-forward size, leading dense layers | `.expert_count`, `.expert_used_count`, `.expert_feed_forward_length`, `.leading_dense_block_count` | MoE badge and [MoE plan](moe.md) |
| MTP heads | `.nextn_predict_layers` | [Speculative decoding](presets.md#speculative-decoding-mtp) without a draft file |
| Tensor table | names, types and shapes of every tensor | Exact weight and per-layer expert sizes |
| Chat template present | `tokenizer.chat_template` | Model metadata (`has_chat_template`) |

The **Models** page in the web UI shows, per model: display name and id, badges for *In memory*, *MoE* with experts × active experts (for example *MoE 128×8*), *Vision* (from the header, or because a projector file was found for it), *Embedding* and *variant of ...*, then architecture, parameter count, quantization, size on disk and the [fit estimate](presets.md#fit-levels) for the model's preset.

`enif ls` prints the same from the command line:

```bash
enif ls
enif ls --dir /mnt/usb/gguf    # also scan another folder for this listing
```

```text
MODEL ID                                     QUANT      PARAMS   SIZE       VRAM FIT
--------------------------------------------------------------------------------------------
unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q…  Q4_K_M     31B      17.28 GiB  Partial Offload
Mistral-7B-Instruct-Q4_K_M                   Q4_K_M     7.2B     4.07 GiB   Full GPU
```

`enif ls` reads the local `config.toml`, so run it on the server (as the service user with its `ENIF_HOME` for a system install).

## Downloading from Hugging Face

### Search

**Web UI:** **Models → Discover** (Operator role). Toggle between **GGUF**, **Safetensors** and **MLX** repositories, sort by **Trending**, **Downloads**, **Likes**, **Last modified**, **Newest** or **File size** (ascending or descending), and browse the hardware-aware **Recommendations** strip highlighting hot, loadable models (zero-download repos are excluded). Typing an exact `org/repo` looks that repository up directly. For **MLX** repositories (such as `mlx-community/*`), click the repo to download all required config, tokenizer and `.safetensors` files straight into `models_dir` in one click for immediate Apple Silicon serving. For **Safetensors** repositories, click **Convert** to jump straight into **Models → Convert**. Pick a GGUF repository to see its files: one row per quantization (shards grouped), with size, quantization and a quick fit estimate. Vision projectors and MTP draft files are listed too, marked *Vision projector* and *MTP draft* (without a fit estimate); importance-matrix and vocabulary files are not.

**CLI:**

```bash
enif search "Qwen3 Coder"             # 12 results by default
enif search "gemma 3" --limit 30      # up to 50
```

### Download

Click **Download** on a file row. The **Downloads** tab shows progress, speed and status (*Queued*, *Downloading*, *Verifying*, *Completed*, *Paused*, *Cancelled*, *Failed*) and lets you pause, resume and cancel. When a download finishes, Enif rescans and the model appears in the library.

Files go to `<models folder>/<org>/<repo>/<file name>`. Subfolders inside the repository are not recreated; all files of a repository land in one folder. Characters other than letters, digits, `-`, `_` and `.` in the org and repo names become `_`.

**Resume.** Each file downloads to `<file name>.part` first and is renamed when complete. A paused, failed or interrupted download continues where it stopped, using an HTTP range request; starting the same download again after a server restart resumes from the existing `.part` file as well. A file that already exists with the expected size is skipped. **Cancel** on a running download deletes its partial file; a paused download that you cancel keeps its `.part` file until you delete it.

**SHA256 verification.** Hugging Face publishes a SHA256 hash for every file stored in Git LFS, which covers GGUF weights. Enif hashes each downloaded file and compares it before renaming it (status *Verifying*). A mismatch fails the download with both hashes in the error and deletes the partial file, so starting the download again begins from scratch instead of appending to the corrupt data.

The list of downloads lives in memory and is empty after a restart; the files stay.

### Hugging Face token

Gated repositories (for example models that require accepting a license) need a Hugging Face access token. Set it as an admin under **Settings → Storage → Hugging Face token**, or as `hf_token` in `config.toml`. Enif sends it as a bearer token for searches, file listings and downloads. The management API never returns it.

```toml
hf_token = "hf_..."
```

You also have to accept the model's terms on the Hugging Face website with the account that owns the token.

### `enif pull`

`enif pull` downloads a model from the command line:

```bash
enif pull bartowski/Qwen2.5-Coder-14B-Instruct-GGUF                 # picks a quantization
enif pull bartowski/Qwen2.5-Coder-14B-Instruct-GGUF --quant Q5_K_M
```

- Without `--quant`, it takes the first of `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0` the repository offers, else the smallest file.
- `--quant` matches the quantization label (any case) or any file name that contains the text.
- It prints the selected file, its estimated GPU memory and fit for the default preset, then a progress line. Interrupt it with Ctrl+C and run it again to resume.
- Projectors and other auxiliary files are not offered.

`enif pull` downloads on the machine where you run it, into the models folder of that machine's `config.toml`, and uses that file's `hf_token`. Afterwards it asks the server at `--server-url` (default: the local server address from the config) to rescan, which only helps when the server runs on the same machine. For a system install, run it as the service user so the file lands in the server's folder:

```bash
sudo -u enif ENIF_HOME=/var/lib/enif enif pull unsloth/Qwen3-30B-A3B-GGUF --quant Q4_K_M
```

For a remote server, download through its web UI instead.

### Through the API

The web UI's Discover tab uses these endpoints, which you can script (Operator role, see [API reference](api.md)):

```bash
# Search, then list a repository's files (each entry is a download "option")
curl -H "Authorization: Bearer $ENIF_API_KEY" "http://<enif-host>:1234/api/hf/search?q=qwen3%20coder"
curl -H "Authorization: Bearer $ENIF_API_KEY" "http://<enif-host>:1234/api/hf/files?repo=unsloth/Qwen3-30B-A3B-GGUF"

# Start a download: post one option object from the file list unchanged
curl -X POST -H "Authorization: Bearer $ENIF_API_KEY" -H "Content-Type: application/json" \
  -d '{"option": { ...one entry of "files"... }}' http://<enif-host>:1234/api/downloads

# List, pause, resume, cancel, clear finished
curl -H "Authorization: Bearer $ENIF_API_KEY" http://<enif-host>:1234/api/downloads
curl -X POST -H "Authorization: Bearer $ENIF_API_KEY" http://<enif-host>:1234/api/downloads/<id>/pause
curl -X DELETE -H "Authorization: Bearer $ENIF_API_KEY" http://<enif-host>:1234/api/downloads
```

The file list from `/api/hf/files` includes projectors and MTP drafts (marked `is_mmproj` / `is_auxiliary`), including imatrix and vocabulary files. The web UI's Discover tab lists projectors and MTP drafts as well; `enif pull` only offers main model files. The desktop app lists them too (marked *MMPROJ* and *AUX*).

## Importing files you already have

Import adds a single `.gguf` file that is already on the server's disk.

**Web UI:** **Models → Import** (Admin role). Enter the path as the server sees it, for example `/srv/models/model-Q4_K_M.gguf`, and choose whether to copy it.

**Desktop app:** **Import GGUF** picks a file (linked, not copied); **Add folder** adds a whole folder.

**API:**

```bash
curl -X POST -H "Authorization: Bearer $ENIF_API_KEY" -H "Content-Type: application/json" \
  -d '{"path": "/srv/models/model-Q4_K_M.gguf", "copy": false}' \
  http://<enif-host>:1234/api/models/import
```

| Mode | What happens | Use it when |
|---|---|---|
| Link (`copy: false`, default) | The file stays where it is. If its folder is not yet a model folder, Enif adds that folder to *Additional model folders* | The file is on a large disk you want to keep using, or other tools use it too |
| Copy (`copy: true`) | The file is copied to `<models folder>/imported/` | You want everything in the models folder, for example before removing a USB drive |

Linking adds the whole folder, so every other `.gguf` file in it (and in its subfolders) also appears in the library. Copy works on one file only; for a split model, link its folder or copy all shards into the models folder by hand and rescan.

You can also simply place files in a model folder (any subfolder layout) and click **Rescan**.

## Quantizing and converting models

Enif can quantize local GGUF models and convert Safetensors checkpoints directly from **Models → Convert** (Operator role) or the CLI (`enif quantize`, `enif convert`). **No system Python installation is required** unless you convert Safetensors models: Enif downloads `uv` and manages isolated Python 3.12 virtual environments on demand under `<runtime_dir>/tools/`.

- **GGUF quantization + imatrix.** Uses `llama-quantize` and `llama-imatrix` shipped alongside your `llama.cpp` runtime (shown under **Hardware & Runtime → Conversion & quantization tools**). Supported recipes are **Fit this server** (sweeps from `Q8_0` down to find the highest quality that fits), **Standard**, **Smart MoE** (keeps embeddings, output, attention and shared experts at `Q6_K` while quantizing routed experts), and **Custom** (`--tensor-type` rules). Requantizing an already lossy GGUF (`< Q8_0`) requires explicit opt-in.
- **Safetensors → GGUF.** Install the **Safetensors → GGUF Converter** (`uv` + `convert_hf_to_gguf.py`) from **Hardware & Runtime** or with `enif convert install gguf`. Convert a Hugging Face repository (optionally pinned with `--revision`) or an Admin-only local folder on the server to `q8_0` (default, halves scratch space), `bf16`, `f16` or `f32`, and optionally run `llama-quantize` (with optional imatrix) immediately afterward.
- **Safetensors → MLX (Apple Silicon macOS).** On Apple Silicon Macs, install the **Safetensors → MLX Converter** (`uv` + `mlx-lm`) to convert Safetensors checkpoints (with optional `--revision` for Hub repos) to 2/3/4/6/8-bit MLX directories with configurable group size (32/64/128) and floating-point dtype. On other platforms the tool is marked *Apple Silicon macOS only*. The same managed `mlx-lm` environment powers native MLX serving on Apple Silicon; see [Specification](SPEC.md#mlx-engine-on-apple-silicon-status).

Every job runs inside a temporary scratch directory under `models_dir`, checks available disk space before starting (`POST /api/convert/plan`), verifies outputs before moving them into place, and cleans up temporary files on completion or cancellation. Local folder inputs, calibration file paths, deleting source GGUFs and installing converter tools require the **Admin** role.

## Vision projectors (mmproj)

Vision models need a projector file (`mmproj-*.gguf`) next to the language model weights. Enif finds it automatically and starts `llama-server` with `--mmproj <file>`.

For each model, Enif looks for a file whose name contains `mmproj`:

1. in the model's own folder,
2. then in the folder directly above it, but only when that folder is not the models folder itself. Hugging Face repositories often keep the projector at their root and each quantization in a subfolder; this finds it.

Enif goes no further up, and it never looks outside the model folder. A projector lying loose in the models folder, or in an organisation folder such as `models/bartowski/`, is not attached to models in deeper folders, so a stray file cannot turn unrelated models into vision models. It is only used by model files that lie in the same folder. Keep one projector per folder. If a folder holds several, Enif uses one of them.

A model counts as a vision model when its GGUF header has vision keys or a vision architecture name. The web UI also shows the *Vision* badge when a projector file was found for the model, unless the projector generates audio: then it is a [text-to-speech model](#text-to-speech-models). The projector's size is added to the model's planned GPU memory.

To get a projector, download it from **Models → Discover** in the web UI, with the desktop app or the [API](#through-the-api), or copy it into the model's folder by hand, then rescan.

## MTP draft models

Multi-token prediction (MTP) drafts speed up generation with [speculative decoding](presets.md#speculative-decoding-mtp). Enif treats a `.gguf` file as a draft when its name (without `.gguf`, any case) is `mtp`, starts with `mtp-` or `mtp_`, ends with `-mtp` or `_mtp`, or contains `-mtp-` or `_mtp_`. Example: `mtp-Qwen4-35B-A3B-BF16.gguf`.

For each model, Enif looks for a draft:

1. in the model's own folder,
2. in a subfolder named `MTP` (any case) of the model's folder,
3. in the folder directly above the model's folder, unless that is the models folder itself.

Like projectors, drafts are never picked up from further up or from the models folder itself.

```text
models/unsloth/Qwen4-35B-A3B-GGUF/
├── mmproj-F16.gguf                         projector for every quantization below
└── UD-Q8_K_XL/
    ├── Qwen4-35B-A3B-UD-Q8_K_XL.gguf       the model
    └── MTP/
        └── mtp-Qwen4-35B-A3B.gguf          its draft
```

The draft is only used when the model's preset turns speculative decoding on. Models with MTP heads inside the file (header key `nextn_predict_layers`) need no draft file.

## Model variants

A **variant** is a second (third, ...) configuration of one model file under its own name, for example a long-context version with a quantized KV cache and experts in RAM next to the fast default version. A variant:

- uses the same file as its base model,
- appears as a model of its own in the library, `/v1/models`, [routing presets](providers-and-routing.md) and the scheduler,
- has its own [load preset](presets.md) and its own [auto-tune](presets.md#auto-tune) results,
- can be loaded at the same time as its base model if memory allows (each runs its own `llama-server`).

### Creating a variant

**Web UI:** on the Models page, click the copy button on a model row (Admin role). Enter the **Model name** (the id clients send; suggested: `<base id>-variant`) and an optional **Display name**. The variant starts with a copy of the base model's current preset, and the preset studio opens on it so you can change what makes it different.

**API** (Admin role):

```bash
curl -X POST -H "Authorization: Bearer $ENIF_API_KEY" -H "Content-Type: application/json" \
  -d '{"id": "qwen3-30b-long", "model": "unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q4_K_M", "display_name": "Qwen3 30B (128K)"}' \
  http://<enif-host>:1234/api/variants
```

Naming rules: letters, digits and `- _ . / : +`, up to 120 characters, not already used by another model (compared ignoring case). The base must be a real model file, not another variant.

Variants are stored in `config.toml`, with their preset under their own id:

```toml
[[model_variants]]
id = "qwen3-30b-long"
model = "unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q4_K_M"
display_name = "Qwen3 30B (128K)"

[model_presets.qwen3-30b-long]
context_length = 131072
kv_cache_k = "q8_0"
kv_cache_v = "q8_0"
moe_offload = "all_cpu"
```

If the base file disappears, the variant is hidden until it comes back. If a real model file later gets the same id, the file wins and the variant is hidden.

### Removing a variant

Click the trash button on the variant's row, or:

```bash
curl -X DELETE -H "Authorization: Bearer $ENIF_API_KEY" \
  http://<enif-host>:1234/api/variants/qwen3-30b-long
```

This removes the variant and its preset and unloads it if it is loaded. The model file is kept.

## Embedding models

Enif treats a model as an embedding model (badge *Embedding*) when its architecture is `bert`, `nomic-bert`, `jina-bert-v2`, `bge` or `roberta`, or when its header defines a pooling type. Enif then always starts it with `--embeddings`, so it serves `/v1/embeddings`:

```bash
curl http://<enif-host>:1234/v1/embeddings \
  -H "Authorization: Bearer $ENIF_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "nomic-embed-text-v1.5.f16", "input": ["first text", "second text"]}'
```

Embedding models are small, so they usually fit next to a chat model. To use a chat model for embeddings as well, turn on **Embeddings** in its preset. See [Clients](clients.md) for connecting RAG tools.

## Text-to-speech models

llama.cpp runs text-to-speech models as a language model plus a projector (`mmproj-*.gguf`) that turns its output into audio. Enif reads the projector's header: when it says the projector generates audio (`clip.has_gen_audio_encoder`), the model is a text-to-speech model (badge *Text-to-speech*, *TTS* in the desktop app). It is started with `llama-server` like any other model and serves [`/v1/audio/speech`](api.md#post-v1audiospeech); chat requests to it are rejected. It needs a llama.cpp build with TTS support (1.0.0 or newer).

Download the model file and its projector into one folder, for example from **Models → Discover** (search `ZONOS3-Mini-GGUF`). TTS models are small, so pin one next to your chat and Whisper models for voice assistants (see [Presets](presets.md)).

### Recommended models

The ggml-org GGUF conversions below were compared on one 16 GB GPU (Vulkan) with 40 assistant-style sentences each in German, English, Chinese and Japanese, including dates, times, amounts and technical terms. Whisper transcribed every clip back, and every difference was checked by hand.

| Model | Files (Q8_0 + projector) | Languages | Wrong words in 40 sentences (de / en / zh / ja) | Speed | Voices |
|---|---|---|---|---|---|
| **ZONOS3 Mini** (`ggml-org/ZONOS3-Mini-GGUF`) | 2.0 GB | 43, with number reading for de, en, fr, es, it, pt, ja, zh | 0 / 0 / 0 / 3 | 3.7× real time, first audio after 0.25 s | 27 built in (none for Japanese), voice cloning |
| **Qwen3-TTS 1.7B** (`ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF`) | 2.3 GB | zh, en, de, ja, ko, fr, ru, pt, es, it | 1 / 0 / 1 / 1 | 2.6× real time, whole sentence at once | voice cloning only |
| VoxCPM2 (`ggml-org/VoxCPM2-GGUF`) | 3.6 GB | 30 | 4 / 0 / 1 / 3 | 2.9× real time | voice design or cloning |

- **ZONOS3 Mini** is the default choice: no errors in German, English and Chinese, the fastest, and built-in voices that Enif picks per language. Its Japanese errors were readings of kanji numerals and dates (二〇一九年, 三月末).
- **Qwen3-TTS 1.7B** is the most accurate in Japanese. It has no built-in voices: without a reference clip (`speaker_ref_b64` with `speaker_ref_text`) it speaks with its default voice.
- **VoxCPM2** made the most errors, including a wrong amount. With voice design (a description in parentheses before the text) every request gets a different voice.

All three models are Apache-2.0. ZONOS3 Mini's model card states Apache-2.0, but its repository has no licence file.

### ONNX speech & audio models (managed ONNX Runtime)

Enif supports a managed ONNX Runtime engine for speech and transcription models. Install the official ONNX Runtime shared library once from **Hardware & Runtime** or via `enif runtime install --engine onnx` (or point `custom_onnx_runtime_path` / `ORT_DYLIB_PATH` at an existing `onnxruntime` library). Enif downloads the matching CPU, NVIDIA CUDA (Windows/Linux x64), or Apple CoreML (macOS Apple Silicon) release from `microsoft/onnxruntime`, verifies it with `enif onnx-serve --ort-lib <lib> --check`, and runs each loaded model in its own supervised child process (`enif onnx-serve`), with full health-checking, idle-unloading, pinning, and rollback support.

Tiny CPU speech families (`tiny-voca`) always run on the CPU with **no VRAM and no GPU model slot**: they load next to your GPU models even when every slot (`max_loaded_models`) is in use, and are never evicted to make room for LLMs. Larger GPU-capable families (`Kokoro`, `Parakeet TDT`) automatically use CUDA, CoreML, or Windows DirectML (via `microsoft.ml.onnxruntime.directml` for AMD/Intel/NVIDIA GPUs) when a GPU-capable ONNX Runtime is installed (counting toward GPU slots and VRAM), and fall back to CPU with 0 VRAM when forced to CPU (`gpu_layers = 0`) or on a CPU-only runtime.

Supported families:

| Model | Task | Language | Voices | Notes |
|---|---|---|---|---|
| **Kokoro-82M** (`onnx-community/Kokoro-82M-v1.0-ONNX`) | Speech (`/v1/audio/speech`) | English (US & UK), Spanish, Italian, Portuguese (BR), French | 50+ (`af_heart`, `bf_emma`, `ef_dora`, `ff_siwis`, `if_sara`, `pf_dora`, plus weighted blends like `0.6*af_heart+0.4*af_bella`) | Apache-2.0. GPU-capable (CUDA / CoreML / DirectML / CPU); pure-Rust `dizione` → Misaki IPA plus rule-based multilingual phonemizers with number/decimal/percent verbalization (zero GPL eSpeak). |
| **tiny-voca** (`n4ze3m/tiny-voca`) | Speech (`/v1/audio/speech`) | English | `F2`, `M2` | Apache-2.0. About 27 MB with its `dizione` phonemizer. CPU-only (0 VRAM, 0 GPU slots); reads numbers, dates, times, prices, units, abbreviations and homographs. |
| **apptor-tiny-tts** (`apptor/apptor-tiny-tts`) | Speech (`/v1/audio/speech`) | German | `F2`, `M2` | Apache-2.0 (Vocos vocoder MIT). 4.5M parameters, about 50 MB with companions. CPU-only; reads German numbers, dates, times, prices and formulas. |
| **apptor-tiny-tts-at** (`apptor/apptor-tiny-tts-at`) | Speech (`/v1/audio/speech`) | German (Austrian accent) | `F2`, `M2`, `F2-standard`, `M2-standard` | Apache-2.0. Same voices with an accent control: send `"accent": 0` (standard German) up to `1.6` (strong Austrian accent). |
| **Parakeet-TDT 0.6B v2 / v3** (`istupakov/parakeet-tdt-0.6b-v3-onnx`, `v2-onnx`) | Transcription (`/v1/audio/transcriptions`) | v2: English · v3: 25 European languages (incl. EN, DE) | — | CC-BY-4.0. GPU-capable (CUDA / CoreML / DirectML / CPU); INT8 (~660 MB), FP16, or FP32. Accepts WAV/PCM plus pure-Rust `mp3`/`flac`/`ogg`/`m4a`/`mp4`/`aac`/`webm`/`alac` decoding (2-hour cap); supports `json`, `text`, `verbose_json`, `srt`, and `vtt`. |

In addition, installing ONNX Runtime automatically fetches **Silero VAD** (`v6.3`, MIT, ~2 MB, SHA-256 verified) for `/v1/realtime` voice calls, replacing the adaptive RMS energy threshold with neural speech detection (falling back automatically to RMS if ONNX Runtime or Silero VAD is not installed).

**Download.** Enter the repository id (for example `onnx-community/Kokoro-82M-v1.0-ONNX`, `istupakov/parakeet-tdt-0.6b-v3-onnx`, `n4ze3m/tiny-voca`, or `apptor/apptor-tiny-tts`) in **Models → Discover**, or run `enif pull <repo>`. Enif downloads only the required ONNX and companion files:

- **Kokoro-82M (`onnx-community/Kokoro-82M-v1.0-ONNX`)** — pick a quantization (`Q8F16`, `INT8`, `FP16`, `FP32`); Enif bundles `config.json`, `tokenizer.json`, `voices/*.bin`, and the Apache-2.0/BSD `dizione` `phonemizer/*` files automatically.
- **Parakeet-TDT (`istupakov/parakeet-tdt-0.6b-v{2,3}-onnx`)** — pick `INT8` (recommended), `FP16`, or `FP32`; Enif bundles the matching encoder (+ `.onnx.data` for FP32), `decoder_joint-model*.onnx`, `nemo128.onnx`, `vocab.txt`, and `config.json`.
- **English tiny-voca (`n4ze3m/tiny-voca`)** — keeps the repository layout (`onnx/model.onnx`, `config.json`, `phonemizer/{lexicon.tsv, align.json, g2p.json, g2p.npz, homographs.json}`), skipping PyTorch checkpoints, samples and custom JS GGUFs. A flat layout (`model.onnx` + `config.json` + `phonemizer/` in one folder) is also recognised.
- **German (`apptor/apptor-tiny-tts*`)** — downloads into one folder:

| File | Role |
|---|---|
| `apptor-tiny-tts-de.onnx` + `.json` | the speech model and its description (voices, phoneme symbols, sample rate) |
| `apptor-g2p-de.onnx` + `.json` | letter-to-sound model, **required** |
| `apptor-vocos-de.int8.onnx` | vocoder, optional (without it the voice sounds buzzy) |

A model whose required phonemizer or letter-to-sound companion is missing is not listed (the log says what is missing); companion files are never listed as models of their own.

**Speed.** On a desktop CPU a sentence takes a few tens of milliseconds (about 40x faster than real time with 4 threads), so voice calls start speaking almost at once. The preset sets the CPU threads per request (default 4) and how many requests run at once (default 2; each one holds its own copy of the model in RAM).

**Voices.** Send one of the model's voice names, or any OpenAI voice name: `coral`, `nova`, `sage`, `shimmer` and `marin` map to `F2`, `ash`, `ballad`, `echo`, `fable`, `onyx`, `verse` and `cedar` to `M2`, everything else to the model's default (`F2`).

**Limitations.** The ONNX engine is not a general ONNX model loader:

- It runs only supported model families with dedicated front ends. Arbitrary unrecognised `.onnx` files do not appear in the model list.
- GPU acceleration uses CUDA (NVIDIA on Windows/Linux x64), CoreML (Apple Silicon macOS), or DirectML (installed automatically from NuGet `microsoft.ml.onnxruntime.directml` on Windows AMD/Intel/NVIDIA hosts); tiny-voca models intentionally stay on CPU because they are faster there than GPU transfer overhead.
- Speech endpoints support `wav`, `pcm`, `flac`, `mp3`, `opus` (pure Rust with Lanczos-3 resampling), and `aac` (via `ffmpeg` on `PATH`, falling back to WAV if absent), plus sentence-by-sentence streaming (`stream_format: "sse"` and `"audio"`).

### Voices and languages

OpenAI clients send OpenAI voice names and no language. For a local model Enif replaces an unknown voice with the model's voice for the detected language and sets the language for models that use it; see [`/v1/audio/speech`](api.md#post-v1audiospeech) for the rules. To keep one voice for every language, send one of the model's voice names. ZONOS3 Mini ships these (name, language or style, F/M):

`Savannah_en-American_F_1`, `Wyatt_en-American_M_1`, `Imogen_en-British_F_1`, `Rupert_en-British_M_1`, `Cillian_en-Irish_M_1`, `Jett_en-energetic_M_1`, `Thaddeus_en-announcervoice_M_1`, `Willow_en-asrm_F_1`, `Morgana_en-witch_F_1`, `Sakura_en-anime_F_1`, `Liesel_de_F_1`, `Wolfgang_de_M_1`, `Meilin_zh-energetic_F_1`, `Haoran_zh-energetic_M_1`, `Seoyeon_ko_F_1`, `Minjun_ko_M_1`, `Gaspard_fr_M_1`, `Ginevra_it_F_1`, `Lorenzo_it_M_1`, `Leonor_pt_F_1`, `Thiago_pt_M_1`, `Ximena_es_F_1`, `Rodrigo_es_M_1`, `Ananya_hi_F_1`, `Arjun_hi_M_1`, `Sravya_te_F_1`, `Chaitanya_te_M_1`.
