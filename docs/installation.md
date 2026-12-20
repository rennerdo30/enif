# Installation

This page covers every way to install, update and remove Enif: the Windows installer, the macOS and Linux archives, the one-line Linux server installer, Docker, and a manual install. It also explains how Enif installs the llama.cpp runtime that actually runs your models. If you only want to get a first model running, start with [Getting started](getting-started.md) and come back here when you need details.

## Which package to use

Every release on GitHub Releases ships these packages, plus a `SHA256SUMS.txt` file with the checksum of each archive.

| Package | File | Contains | Use it for |
|---|---|---|---|
| Windows setup | `enif-<version>-setup.exe` | Desktop app and `enif.exe` CLI | A desktop PC, with automatic updates |
| Windows portable | `enif-<version>-windows-x64.zip` | Desktop app and `enif.exe` CLI | A copy you can run from any folder |
| macOS | `enif-<version>-macos-aarch64.tar.gz` | `enif-gui` and `enif` | Apple Silicon Macs |
| Linux desktop | `enif-<version>-linux-x86_64.tar.gz` | `enif-gui` and `enif` | Linux x86_64 desktops |
| Linux server | `enif-<version>-linux-<x86_64\|aarch64>-server.tar.gz` | `enif` only (server, CLI, web UI) | Headless servers |
| Container images | `ghcr.io/rennerdo30/enif` | `enif` only | Docker and Kubernetes hosts |

The `enif` binary always contains the full server: the OpenAI-compatible API, the scheduler, the llama.cpp process manager and the browser UI. The desktop app (`enif-gui`) runs the same server inside the app window.

Enif does not bundle llama.cpp. After installing Enif you install a llama.cpp runtime for your GPU, which most installers do for you. See [The llama.cpp runtime](#the-llamacpp-runtime).

## Windows

### Setup (recommended)

Run `enif-<version>-setup.exe`. The installer:

- installs for the current user only, without admin rights, into `%LOCALAPPDATA%\Programs\enif` (you can pick another folder on the directory page);
- copies `enif-gui.exe`, `enif.exe`, `LICENSE.txt`, `THIRD-PARTY-NOTICES.txt` and `uninstall.exe`;
- creates a Start menu shortcut named **Enif**;
- adds an entry under **Settings → Apps → Installed apps**;
- does **not** change `PATH`. To use the CLI, call it by its full path or add the folder to your `PATH` yourself:

  ```powershell
  & "$env:LOCALAPPDATA\Programs\enif\enif.exe" hw
  ```

The last page offers to start Enif. The desktop app starts its local server on `http://127.0.0.1:1234` and serves the web UI on the same address.

If Enif is running while you install, the setup asks you to close every Enif window first. For unattended installs, the standard NSIS switch `/S` runs the setup silently.

### Portable zip

Unpack `enif-<version>-windows-x64.zip` anywhere and run `enif-gui.exe` (or `enif.exe serve`). The portable copy does not update itself; it shows a link to the release page instead.

A portable copy still stores settings and models in your user profile (see [Operations: files and directories](operations.md#files-and-directories)). To keep everything next to the program, set `ENIF_HOME` before starting it:

```powershell
$env:ENIF_HOME = "D:\enif-data"
.\enif-gui.exe
```

### Automatic updates

An installed copy (one that runs from `%LOCALAPPDATA%\Programs\enif`; a copy installed into another folder is treated like a portable one) checks GitHub Releases once a day in the background, and whenever you choose **Check for updates**. When a newer release exists, Enif downloads `SHA256SUMS.txt` and the new setup, checks the setup's SHA-256 checksum in memory and again on disk, and only then runs it with `/S /UPDATE`. The setup waits up to 30 seconds for Enif to close, replaces the files and starts Enif again.

| Variable | Effect |
|---|---|
| `ENIF_UPDATE_CHANNEL=stable` | Offer only stable releases |
| `ENIF_UPDATE_CHANNEL=beta` | Offer the newest release, beta or stable |
| (unset) | Follow the channel of the running version: a beta build follows `beta`, a stable build follows `stable` |
| `ENIF_NO_UPDATE` (any value) | Turn update checks off |

### Uninstall

Use **Settings → Apps → Installed apps → Enif → Uninstall**, or run `uninstall.exe` in the install folder (`uninstall.exe /S` for a silent uninstall). The uninstaller removes the program files, the Start menu shortcut and the Installed apps entry. It keeps your data:

- settings in `%APPDATA%\rennerdo30\enif\config\`
- models, runtimes, accounts and statistics in `%LOCALAPPDATA%\rennerdo30\enif\data\`

Delete those folders yourself if you want a clean removal.

## macOS

Enif for macOS needs Apple Silicon. The release archive is a plain `.tar.gz` with two binaries, `enif-gui` and `enif`; there is no `.app` bundle.

The simplest way to install both is the install script, which places them in `~/.local/lib/enif`, links them into `~/.local/bin` and installs the Metal build of llama.cpp:

```bash
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sh
```

You can also unpack the archive by hand and run the binaries from where you put them. The release binaries are not notarized, so macOS may refuse to open a copy you downloaded with a browser. Removing the quarantine flag lets it run:

```bash
xattr -d com.apple.quarantine enif enif-gui
```

To run the server in the background whenever you are logged in, install a launchd agent:

```bash
enif service install                  # listens on 0.0.0.0:1234 by default
enif service install --host 127.0.0.1 # this Mac only
```

This writes `~/Library/LaunchAgents/dev.rennerdo30.enif.plist`, starts the server and restarts it if it crashes. It logs to `~/Library/Logs/Enif/enif.log`. The agent runs in your login session, where Metal is available; to start Enif at boot, turn on automatic login for that user. See [Operations: the background service](operations.md#the-background-service) for the commands.

`--system` is not available on macOS.

## Linux desktop archive

`enif-<version>-linux-x86_64.tar.gz` contains `enif-gui` and `enif` for systems with glibc 2.35 or newer (Ubuntu 22.04+, Debian 12+). Keep the two binaries together for ONNX support. Unpack the archive and run `./enif-gui`, or let the install script do it:

```bash
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sh -s -- --gui
```

On a desktop session (when `DISPLAY` or `WAYLAND_DISPLAY` is set) the script asks whether to add the desktop app even without `--gui`. The desktop app is only built for x86_64; on aarch64 the script installs the server and CLI only.

## Linux server: one-line installer

`install.sh` downloads the right release archive for your CPU, verifies it against `SHA256SUMS.txt`, installs it, downloads a llama.cpp build for your GPU and, for a system install, sets up a systemd service.

```bash
# Whole machine: /opt/enif, a dedicated `enif` user, systemd service on port 1234
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sudo sh -s -- --system

# Current user only, no root
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sh
```

Requirements: Linux on x86_64 or aarch64 with glibc 2.35 or newer, `curl` or `wget`, `sha256sum` or `shasum`, `tar`, and for `--system` root and systemd. On older distributions, use the [Docker image](#docker). The host only needs GPU drivers: for NVIDIA that is the driver, no CUDA toolkit (see [CUDA libraries](#cuda-libraries)).

### System-wide or user install

| | `--system` | Default (user) |
|---|---|---|
| Program | `/opt/enif` | `~/.local/lib/enif` |
| Command links | `/usr/local/bin/enif` | `~/.local/bin/enif` |
| Data (config, accounts, models, runtimes, logs) | `/var/lib/enif` (`ENIF_HOME`) | config in `~/.config/enif/`, everything else in `~/.local/share/enif/` (honours `XDG_CONFIG_HOME` and `XDG_DATA_HOME`) |
| Runs as | system user `enif` | you |
| Service | systemd system service, started and enabled | none; run `enif serve` or `enif service install --user` |
| Default address | `0.0.0.0:1234` (whole network) | `127.0.0.1:1234` when you run `enif serve` |

Choose `--system` for a shared GPU server. Choose the user install for a workstation, or when you cannot use root. If `~/.local/bin` is not on your `PATH`, the script prints the line to add to `~/.profile`.

### Options

Pass options after `sh -s --`. The action (`install`, `update`, `uninstall`) comes first; `install` is the default.

| Option | Default | Effect |
|---|---|---|
| `--system` | off (user install) | Install for the whole machine with a systemd service. Needs root. Linux only. |
| `--user` | on | Install for the current user (the default). |
| `--gui` | ask on desktop sessions | Also install the desktop app (Linux x86_64 and macOS). |
| `--no-gui` | | Never install or ask about the desktop app. |
| `--host ADDR` | `0.0.0.0` | Listen address of the system service. |
| `--port PORT` | `1234` | Port of the system service. |
| `--no-service` | | With `--system`: install files but no systemd service. Also lets the script run where systemd is missing. |
| `--no-runtime` | | Skip downloading llama.cpp. |
| `--version TAG` | newest release | Install a specific release, e.g. `--version v0.2.0`. Without it the script takes the newest stable release, or the newest pre-release if no stable release exists yet. |
| `--archive FILE` | | Install from a local release archive instead of downloading. A local archive is not checksum-verified. |
| `--purge` | | With `uninstall`: also delete models, runtimes, accounts and settings. |
| `--yes`, `-y` | | Do not ask questions. Questions take their default answer, which is "no" for the desktop app. The one exception is `uninstall --purge --yes`: asking for both is an explicit request, so it deletes the data without asking. |

Examples:

```bash
# System service that only listens on localhost (behind a reverse proxy), port 8080
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sudo sh -s -- --system --host 127.0.0.1 --port 8080

# Air-gapped host: copy the archive and the script over, then
sudo sh install.sh --system --archive ./enif-0.2.0-linux-x86_64-server.tar.gz --no-runtime
```

The script asks for confirmation through `/dev/tty`, so prompts still work when it is piped from `curl`. Without a terminal it uses the default answer.

### What `--system` sets up

1. Creates the system user `enif` with home `/var/lib/enif` and no login shell, and gives it `/var/lib/enif`.
2. Installs the llama.cpp runtime as that user (`ENIF_HOME=/var/lib/enif enif runtime install`).
3. Runs `enif service install --host <host> --port <port>`, which adds `enif` to the `video` and `render` groups (where they exist, for access to GPU device nodes), writes `/etc/systemd/system/enif.service` and runs `systemctl enable --now enif`.

The unit file looks like this:

```ini
[Unit]
Description=Enif local AI model server
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=/opt/enif/enif serve --host 0.0.0.0 --port 1234
User=enif
Group=enif
Environment=ENIF_HOME=/var/lib/enif
WorkingDirectory=/var/lib/enif
ProtectSystem=full
ProtectHome=read-only
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
KillMode=mixed
TimeoutStopSec=30

[Install]
WantedBy=multi-user.target
```

`ProtectHome=read-only` means the service can read model folders under `/home` but not write to them. Keep models you download through Enif in `/var/lib/enif/models` or another folder outside `/home` that the `enif` user owns.

The `--host` and `--port` in `ExecStart` win over the address in Settings, so a changed address in the web UI is replaced by the unit's address at the next service restart. To change the address permanently, reinstall the service:

```bash
sudo enif service install --host 127.0.0.1 --port 8080
```

After installing, open `http://<server>:1234/` and create the admin account (see [First-run setup](security.md#first-run-setup)).

### Update, reinstall and uninstall

```bash
# Update a system install in place (restarts the service if it is running)
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sudo sh -s -- update --system

# Update a user install (restarts the user service if it is running)
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sh -s -- update

# Remove the program, keep data
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sudo sh -s -- uninstall --system

# Remove the program and all data (asks for confirmation)
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sudo sh -s -- uninstall --system --purge

# The same without a question, for scripts: deletes all data right away
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sudo sh -s -- uninstall --system --purge --yes
```

- `update` needs an existing installation of the same kind (it reads the marker file `.enif-install` in the program folder) and keeps whether the desktop app was installed. It does not touch the llama.cpp runtime or the service definition. Binaries are replaced atomically, so a running service keeps working until it is restarted.
- Running `install` again over an existing installation reinstalls the files, installs the newest (or pinned) llama.cpp build and rewrites the service.
- `uninstall` stops and removes the service, removes the command links and the program folder, and keeps `/var/lib/enif` (or your user data folders) and the `enif` user. `--purge` also deletes the data folder, the user configuration folder and the `enif` system user.

## Docker

### Images and tags

| Tag | Platforms | Contents |
|---|---|---|
| `<version>-cuda` (e.g. `0.2.0-cuda`) | linux/amd64 | NVIDIA image based on `nvidia/cuda:12.9.2-runtime-ubuntu24.04` |
| `<version>-rocm` | linux/amd64 | AMD ROCm image based on `ubuntu:24.04` (`ENIF_AUTO_RUNTIME=rocm`) |
| `<version>-cpu` | linux/amd64, linux/arm64 | CPU-only image based on `debian:trixie-slim` |
| `<version>-runpod-serverless` | linux/amd64 | RunPod Queue-Based Serverless worker (CUDA + Python handler) |
| `cuda` | linux/amd64 | Newest stable release, NVIDIA |
| `rocm` | linux/amd64 | Newest stable release, AMD ROCm |
| `cpu`, `latest` | linux/amd64, linux/arm64 | Newest stable release, CPU only |
| `runpod-serverless` | linux/amd64 | Newest stable release, RunPod Queue-Based Serverless |

Pre-releases (versions such as `0.2.0-beta.1`) are published only under their version tags; `cuda`, `rocm`, `cpu`, `runpod-serverless` and `latest` move with stable releases only. Pin a version tag in production so a pull never changes your Enif version unexpectedly.

The CUDA image needs the NVIDIA Container Toolkit on the host and a driver recent enough for CUDA 12.9. For RunPod, Vast.ai, Modal, Lambda Labs, and multi-pod Instant Cluster deployments, see [Cloud deployment](cloud-deployment.md).

### docker run

```bash
docker run -d --name enif --restart unless-stopped \
  --gpus all -p 1234:1234 \
  -v enif-data:/var/lib/enif \
  ghcr.io/rennerdo30/enif:<version>-cuda
```

On the first start the container installs the llama.cpp runtime into the volume, which takes a minute or two. Then open `http://<host>:1234/` and create the admin account with the setup token from the log:

```bash
docker logs enif 2>&1 | grep -i "setup token"
```

The image has a health check (`enif --server-url http://127.0.0.1:1234 health` every 30 seconds, with a 120-second start period), so `docker ps` shows `healthy` once the server answers.

### docker compose

The repository's `docker-compose.yml` is a ready-to-use example for NVIDIA GPUs:

```yaml
services:
  enif:
    image: ghcr.io/rennerdo30/enif:cuda   # or a version tag such as 0.2.0-cuda
    restart: unless-stopped
    ports:
      - "1234:1234"
    volumes:
      - enif-data:/var/lib/enif
      # - /srv/models:/models:ro          # an existing GGUF collection, read-only
    environment:
      ENIF_AUTO_RUNTIME: cuda
      # ENIF_OIDC_CLIENT_SECRET: "change-me"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

volumes:
  enif-data:
```

For a CPU-only machine use the `cpu` image and remove the `deploy` block. Start it with `docker compose up -d` and find the setup token with `docker compose logs enif | grep -i "setup token"`.

### Volumes and storage

Everything Enif keeps lives in `/var/lib/enif` inside the container (`ENIF_HOME`): `config.toml`, `auth.json`, `models/`, `runtime/`, `logs/`, `usage/` and the local admin token. Mount a volume there or you lose accounts, settings and downloaded models with the container.

To use an existing model collection, mount it (read-only is fine) and add the container path, e.g. `/models`, under **Settings → Storage → Additional model folders**. Models you download through Enif always go to the models folder (`/var/lib/enif/models` by default), which must be writable.

### Running as another user ID

The images run as user `enif` with UID 1000. With a named volume this just works. With a bind mount (`-v /srv/enif:/var/lib/enif`), the host folder must be writable by the container's UID. If UID 1000 is a real account on your host and you do not want it to own the data, create a dedicated user and run the container as that user:

```bash
sudo useradd --system --no-create-home enif
sudo mkdir -p /srv/enif && sudo chown -R enif:enif /srv/enif
id enif    # e.g. uid=999(enif) gid=994(enif)
```

```yaml
services:
  enif:
    user: "999:994"
    volumes:
      - /srv/enif:/var/lib/enif
```

### Environment variables

| Variable | Default in image | Meaning |
|---|---|---|
| `ENIF_MODE` | `serve` | Container mode: `serve`, `runpod-lb`, `runpod-serverless`, or `rpc-worker` (see [Cloud deployment](cloud-deployment.md)) |
| `ENIF_HOME` | `/var/lib/enif` (auto `/workspace/enif` on RunPod pods) | Data folder for config, accounts, models, runtimes and logs |
| `ENIF_AUTO_RUNTIME` | `cuda` (CUDA/serverless), `rocm` (ROCm), `cpu` (CPU) | Runtime the entrypoint installs on first start: `cuda`, `vulkan`, `rocm`, `cpu`, or `off` to skip. It only installs when no runtime is found; it never updates an existing one. |
| `ENIF_OIDC_CLIENT_SECRET` | unset | Client secret for single sign-on; overrides the value in `config.toml` (see [Security](security.md#single-sign-on-with-openid-connect)) |
| `NVIDIA_VISIBLE_DEVICES`, `NVIDIA_DRIVER_CAPABILITIES` | `all`, `compute,utility` (CUDA image) | Which GPUs and driver features the NVIDIA runtime exposes |

The container command is `serve --host 0.0.0.0 --port 1234`. You can append other `enif serve` flags by overriding the command, e.g. `command: ["serve", "--host", "0.0.0.0", "--port", "1234", "--idle-ttl", "600"]`.

### Managing the container

The `enif` CLI inside the container talks to the running server with the local admin token, so you need no API key:

```bash
docker exec enif enif ps
docker exec enif enif unload --all
docker exec enif enif user add admin --role admin       # prints a generated password
docker exec enif enif runtime install --backend cuda    # update llama.cpp
```

To update Enif, pull the new image and recreate the container; the volume keeps all data:

```bash
docker compose pull && docker compose up -d
```

## Manual install

Unpack the server archive anywhere and start the server:

```bash
tar -xzf enif-0.2.0-linux-x86_64-server.tar.gz
cd enif-0.2.0-linux-x86_64-server
ENIF_HOME=/srv/enif ./enif runtime install
ENIF_HOME=/srv/enif ./enif serve --host 0.0.0.0 --port 1234
```

`ENIF_HOME` keeps config, accounts, models, runtimes and logs together in one folder. Without it Enif uses the per-user folders listed in [Operations](operations.md#files-and-directories). Use the same `ENIF_HOME` for every `enif` command that should act on this server's data (`user`, `apikey`, `runtime`).

To run it under systemd without the install script, `enif service install` writes a unit for the binary you call it with (see [What --system sets up](#what---system-sets-up)); `enif service install --user` writes a user unit to `~/.config/systemd/user/enif.service`. Both listen on `0.0.0.0:1234` unless you pass `--host` and `--port`. On other service managers (runit, OpenRC, Windows services), run `enif serve` with your manager of choice; `enif service` only supports systemd and launchd.

To build Enif from source, see [Development](development.md).

## The llama.cpp runtime

Enif runs every model in its own `llama-server` process from llama.cpp. It downloads official prebuilt llama.cpp releases from the `ggml-org/llama.cpp` GitHub repository; you can also point it at a `llama-server` you built yourself.

Install a runtime in any of these ways:

- **Web UI or desktop app:** **Hardware & Runtime → Install runtime** (admins only in the web UI).
- **CLI:** `enif runtime install`, check it with `enif runtime status`.
- **Installers:** `install.sh` and the Docker entrypoint install one automatically.

```bash
enif runtime install                       # backend from backend_preference, else your hardware
enif runtime install --backend vulkan      # choose a backend
enif runtime install --build b13171        # a specific llama.cpp build
enif runtime status
```

### Automatic backend choice

With `--backend auto` (the default), `enif runtime install` and `enif runtime rollback` follow `backend_preference` from `config.toml`, like the server does. Only when that is `auto` too does Enif pick the backend from the strongest GPU it detects:

| Hardware | Backend |
|---|---|
| Apple Silicon Mac | Metal |
| NVIDIA GPU | CUDA |
| AMD GPU on Linux with `/opt/rocm` present | ROCm |
| Other AMD GPU | Vulkan |
| Intel GPU | Vulkan |
| No GPU detected | CPU |

`enif hw` shows the detected GPUs and the recommended backend. The web UI uses the backend selected on the Hardware & Runtime page; its install and rollback requests with *Auto* follow `backend_preference` as well.

### Builds Enif downloads

When you do not pin a build, Enif looks through the 15 most recent llama.cpp releases and takes the newest one that has an archive for your system:

| System | `cuda` | `vulkan` | `rocm` | `cpu` / `metal` |
|---|---|---|---|---|
| Windows x64 | `bin-win-cuda-12…` (then CUDA 13), plus the matching `cudart-…` archive | `bin-win-vulkan-x64` | `bin-win-rocm…` or `bin-win-hip…` | `bin-win-cpu-x64` |
| Windows arm64 | `bin-win-cuda…-arm64` | `bin-win-vulkan-arm64` | | `bin-win-cpu-arm64` |
| Linux x64 | `bin-ubuntu-cuda-12…` (then CUDA 13); falls back to the Vulkan build if the release has no CUDA build (installed under `runtime/vulkan/` and reported as Vulkan) | `bin-ubuntu-vulkan-x64` | `bin-ubuntu-rocm…-x64` | `bin-ubuntu-x64` |
| Linux arm64 | `bin-ubuntu-cuda…-arm64` | `bin-ubuntu-vulkan-arm64` | | `bin-ubuntu-arm64` |
| macOS arm64 | | | | `bin-macos-arm64` (Metal) |

Each backend has its own folder in the runtime directory (`<data dir>/runtime/<backend>/` by default, `runtime_dir` in `config.toml`), and each build its own subfolder, e.g. `runtime/cuda/b13171/`. You can install several backends side by side; Enif uses the one that matches your backend choice and falls back to any other installed backend.

### Pinning a build

llama.cpp publishes several builds a day, and a new build occasionally breaks or slows down a model. Pin a known-good build so that every install uses it:

- **Web UI:** type the build (e.g. `b13171`) into **Hardware & Runtime → llama.cpp build** and install. The field is saved as the pin.
- **CLI:** `enif runtime install --build b13171` installs the build and saves it as the pin. A running server picks up the new pin after a restart.
- **Config:** set `runtime_build = "b13171"` in `config.toml`.

`enif runtime install` without `--build` installs the pinned build if one is set, else the newest. Clear the field (or remove `runtime_build`) to follow the newest build again.

### Verification and rollback

After downloading and unpacking a build, Enif runs `llama-server --version` (with a 20-second limit). Only if that succeeds does the new build become active. If it fails, Enif deletes the new folder, keeps the previous build active and reports why, for example a too-old C library or a missing shared library.

Enif keeps the active build and the one before it, and deletes older build folders. To switch back to the previous build:

```bash
enif runtime rollback                    # backend from backend_preference, else your hardware
enif runtime rollback --backend cuda
```

or use **Hardware & Runtime → Roll back** in the web UI. Rolling back again switches forward to the newer build. Models that are already loaded keep running on the build they started with; the next load uses the newly active build. Unload and load a model (or restart Enif) to move it.

### glibc and older distributions

Native Enif releases need glibc 2.35 or newer (Ubuntu 22.04+, Debian 12+). On older distributions, run the server and web UI with [Docker](#docker). The CUDA image includes Ubuntu 24.04 and the CPU image includes Debian 13 (both also include `libstdc++6` for dynamically loaded runtimes such as ONNX Runtime).

If Enif starts but verification reports that the downloaded llama.cpp build needs a newer C library, you can also build llama.cpp locally and [use your own `llama-server`](#using-your-own-llama-server).

### CUDA libraries

You do not need the CUDA toolkit. On Windows, Enif downloads the matching `cudart-…` archive and puts the CUDA runtime libraries next to `llama-server.exe`, where it looks for them. On Linux, Enif installs the same way when a release provides such an archive; the NVIDIA driver must be installed on the host in every case. If a CUDA build fails verification with a missing shared library, the error mentions the CUDA runtime or driver. In Docker, the CUDA image already contains the CUDA runtime.

### Using your own llama-server

Set **Settings → Storage → Custom llama-server binary** (`custom_llama_server_path` in `config.toml`) to the full path of a `llama-server` you built. A custom path always wins. Otherwise Enif looks for a runtime in this order:

1. the custom path, if the file exists;
2. the managed runtime for your backend;
3. any other managed backend (CUDA, Vulkan, ROCm, Metal, CPU, in that order);
4. `llama-server` on `PATH`.

`enif runtime status` shows which binary was found and where it came from (`Custom`, `Managed` or `SystemPath`).

## Updating Enif

| Installed with | How to update |
|---|---|
| Windows setup | Automatic (daily check), **Check for updates**, or run the new setup over the old one |
| Windows portable | Unpack the new zip over the old folder |
| `install.sh` (Linux, macOS) | `install.sh update` (add `--system` for a system install, run with `sudo`) |
| Docker | Pull the new image and recreate the container |
| Archive by hand | Replace the binaries, then restart the server |

The desktop app on macOS and Linux tells you about new releases and links to the release page; it does not install them. Updating Enif does not update llama.cpp; install a new runtime separately when you want one. Before updating a server, read [Operations: upgrading safely](operations.md#upgrading-safely).

## Uninstalling

| Installed with | Remove the program | Remove the data too |
|---|---|---|
| Windows setup | Installed apps → Enif → Uninstall | Delete `%APPDATA%\rennerdo30\enif` and `%LOCALAPPDATA%\rennerdo30\enif` |
| `install.sh` | `install.sh uninstall` (`--system` with `sudo`) | Add `--purge` |
| Service only | `enif service uninstall` (`--user` for a user unit) | Data is never touched |
| Docker | `docker rm -f enif` | `docker volume rm enif-data` |
| Manual | Delete the binaries | Delete the data folders listed in [Operations](operations.md#files-and-directories) |
