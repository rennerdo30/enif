# Operating Enif

This page is for running Enif day to day: where it keeps its files, how logging works, how to manage the background service, how to check that the server is healthy, what to back up, and how to upgrade without surprises. It assumes Enif is installed; see [Installation](installation.md) first.

## Files and directories

Enif keeps two kinds of files: the configuration file `config.toml`, and a data folder with everything else.

### Where they are

If the environment variable `ENIF_HOME` is set, both live in that one folder: `$ENIF_HOME/config.toml` and the data in `$ENIF_HOME/`. Otherwise Enif uses the operating system's per-user folders:

| System | `config.toml` | Data folder |
|---|---|---|
| Linux | `~/.config/enif/config.toml` (`$XDG_CONFIG_HOME/enif/`) | `~/.local/share/enif/` (`$XDG_DATA_HOME/enif/`) |
| macOS | `~/Library/Application Support/dev.rennerdo30.enif/config.toml` | `~/Library/Application Support/dev.rennerdo30.enif/` |
| Windows | `%APPDATA%\rennerdo30\enif\config\config.toml` | `%LOCALAPPDATA%\rennerdo30\enif\data\` |

By install type:

| Install type | `config.toml` | Data folder |
|---|---|---|
| `install.sh --system` (systemd service) | `/var/lib/enif/config.toml` | `/var/lib/enif/` (the unit sets `ENIF_HOME=/var/lib/enif`) |
| `install.sh` user install, Linux desktop archive | `~/.config/enif/config.toml` | `~/.local/share/enif/` |
| macOS (archive, `install.sh`, launchd agent) | macOS row above | macOS row above |
| Windows setup or portable zip | Windows row above | Windows row above |
| Docker | `/var/lib/enif/config.toml` in the volume | `/var/lib/enif/` in the volume (`ENIF_HOME` is set in the image) |
| Manual with `ENIF_HOME=/srv/enif` | `/srv/enif/config.toml` | `/srv/enif/` |

The desktop app and `enif serve` use the same folders, so they share settings, accounts and models when run by the same user. Do not run both at the same time on the same port.

Every `enif` command reads the folders of the user and environment it runs in. Commands that act on a service's data (`enif user`, `enif apikey`, `enif runtime`, and local `enif ps` through the local admin token) must therefore run as the service's user with its `ENIF_HOME`:

```bash
sudo -u enif ENIF_HOME=/var/lib/enif enif user list
```

### What is inside

| Path (relative to the data folder) | Contents | Notes |
|---|---|---|
| `config.toml` (in the config location) | All settings, including secrets you enter | Written atomically, mode `0600` on Linux and macOS. See [Configuration](configuration.md). |
| `auth.json` | Accounts, password hashes, API key hashes, sessions | Mode `0600`. The CLI edits it directly; a running server reloads it within about 2 seconds. |
| `local-admin.token` | Local admin token for the CLI on the same machine | Replaced at every server start. See [Security](security.md#the-local-admin-token). |
| `models/` | Default models folder (`models_dir`) | Hugging Face downloads go to `models/<org>/<repo>/`; unfinished downloads end in `.part`; copied imports go to `models/imported/`. Extra folders from `extra_model_dirs` are only read. |
| `runtime/` | Managed llama.cpp builds (`runtime_dir`) | `runtime/<backend>/<build>/` plus `enif-runtime-meta.json` per backend. See [The llama.cpp runtime](installation.md#the-llamacpp-runtime). |
| `logs/` | Daily log files of `enif serve` | `enif.YYYY-MM-DD.log`, 14 files kept |
| `usage/` | Usage statistics | One JSON file per UTC day (`YYYY-MM-DD.json`), kept 90 days |
| `vram-learned.json` | GPU memory each model really used, per model, backend and preset | Helps estimate the memory needed for a load. |
| `scheduling.json` | Model demand and timing, memory peaks and performance by model, preset and GPU | Helps predict recurring requests and choose between GPUs. See [Automatic scheduling](scheduling.md#automatic-scheduling). |
| `update-check` | Time of the last update check (desktop app) | Safe to delete |

`models_dir`, `extra_model_dirs` and `runtime_dir` can point anywhere (**Settings → Storage**); the table shows the defaults.

## Logging

### What gets logged where

| Program | Console (stdout/stderr) | Files |
|---|---|---|
| `enif serve` | Yes | `<data folder>/logs/enif.YYYY-MM-DD.log`, rotated daily, the newest 14 files kept |
| Other `enif` commands | Yes | No |
| Desktop app | Yes (on Windows release builds there is no console) | No |

For a systemd service, the console output goes to the journal (`journalctl -u enif`). For the macOS launchd agent it goes to `~/Library/Logs/Enif/enif.log`, which Enif does not rotate; the daily files in the data folder are written as well. For Docker, `docker logs enif` shows it.

At the default level you see startup information (hardware, runtime, model count, API and web UI addresses), the first-run setup token, every finished `/v1` request, model loads and unloads, sign-ins and failed sign-ins, and admin actions such as configuration changes, created users and keys, and runtime rollbacks. A request line looks like this:

```text
INFO POST /v1/chat/completions -> 200 | qwen3-30b-a3b | 8421ms queued 1200ms TTFT 950ms 61.3 tok/s
```

Output of the `llama-server` processes is not written to the log. Enif keeps the last 80 lines of each model's output in memory and includes them in the error message when a model fails to start.

### Log levels

Enif uses the standard `RUST_LOG` environment variable (an `EnvFilter` directive list). Without it the filter is:

```text
enif=info,enif_server=info,enif_runtime=info,warn
```

That is: `info` and above from Enif's own code, `warn` and above from libraries. A target matches by prefix, so `enif=debug` covers every Enif crate (`enif_server`, `enif_runtime`, `enif_core`, `enif_hw`, `enif_hf`). Useful settings:

```bash
RUST_LOG=enif=debug enif serve                          # verbose Enif, quiet libraries
RUST_LOG=enif=debug,enif_runtime=trace enif serve       # even more from the process manager
RUST_LOG=warn enif serve                                # warnings and errors only
```

For the systemd service, add the variable with `sudo systemctl edit enif`:

```ini
[Service]
Environment=RUST_LOG=enif=debug
```

then `sudo systemctl restart enif`. For Docker, add it to the container's environment. `RUST_LOG` applies to both the console and the log files.

## The background service

### Linux (systemd)

`enif service install` creates and starts a systemd unit that runs `enif serve`. A system service (run as root) runs as the `enif` user with data in `/var/lib/enif`; `--user` creates a unit for your own account. See [Installation](installation.md#what---system-sets-up) for the unit file.

```bash
sudo enif service install --host 0.0.0.0 --port 1234   # system service
enif service install --user --host 127.0.0.1           # user service
enif service status                                    # or: enif service status --user
sudo enif service uninstall                            # keeps /var/lib/enif and the enif user
```

Day-to-day commands for a system service:

```bash
systemctl status enif
sudo systemctl restart enif
sudo systemctl stop enif
journalctl -u enif -f                 # follow the log
journalctl -u enif --since "1 hour ago"
```

For a user service, add `--user` to `systemctl` and `journalctl` (`systemctl --user restart enif`, `journalctl --user -u enif`). A user service stops when you log out unless lingering is enabled:

```bash
loginctl enable-linger $USER
```

The unit restarts Enif 5 seconds after a crash (`Restart=on-failure`). On stop, systemd sends `SIGTERM` and waits up to 30 seconds before killing what is left.

### macOS (launchd)

```bash
enif service install                 # writes ~/Library/LaunchAgents/dev.rennerdo30.enif.plist and starts it
enif service status                  # launchctl print gui/<uid>/dev.rennerdo30.enif
enif service uninstall               # stops and removes the agent; data and models are kept
tail -f ~/Library/Logs/Enif/enif.log
```

Running `enif service install` again replaces the agent, which is also how you restart it or change its address. launchd restarts the server 5 seconds after it exits with an error, but not after a clean exit. The agent starts when you log in; turn on automatic login to start it at boot.

### Windows (Task Scheduler)

```powershell
enif service install --user          # per-user logon task (no admin required)
enif service install                 # system boot task (run as Administrator)
enif service status                  # queries "Enif Server" (locale-independent state check)
enif service uninstall               # stops and deletes the scheduled task; data and models are kept
```

Creates a hidden Windows Task Scheduler task named `Enif Server` with automatic restart on failure (`PT1M`, up to 999 retries) and unlimited execution time. The desktop app also runs the server while open (and supports opt-in **Minimize to tray** in Server settings).

### Startup and shutdown

At startup, `enif serve` reads `config.toml`, opens the account store, scans the model folders, detects the hardware, writes a new local admin token and starts listening. Command-line flags override the configuration for that run only and are never saved to `config.toml`: `--host`, `--port`, `--cors <true|false>`, `--api-key`, `--jit <true|false>`, `--idle-ttl <seconds>` and `--model <id>` (pre-load a model). See [CLI](cli.md#enif-serve).

Two failure modes to know:

- If `config.toml` cannot be parsed, Enif copies it to `config.invalid-YYYYMMDD-HHMMSS.toml` next to it, logs `Failed to read config at …; using defaults. The file was copied to …` and starts with default settings. Saving settings in the web UI then writes the defaults over `config.toml`; fix the copy and put it back while the server is stopped.
- If `auth.json` exists but cannot be read (for example after a restore left it owned by `root`), `enif serve` refuses to start and names the file, so it never overwrites your accounts.

On `Ctrl+C` or `SIGTERM`, Enif stops accepting requests, stops all `llama-server` processes (releasing GPU memory) and writes pending usage statistics.

## Health checks and monitoring

### Is the server up?

`/health` needs no authentication and returns `200`:

```bash
curl -s http://127.0.0.1:1234/health
# {"status":"ok","service":"enif"}
```

`enif health` calls it with a 4-second timeout, prints `ok` and exits with `0`, or prints an error and exits with `1`. It uses `--server-url` or `ENIF_SERVER_URL`, else the address in `config.toml` (`0.0.0.0` becomes `127.0.0.1`). The Docker image uses it as its health check.

```bash
enif --server-url http://gpu-server-1:1234 health
```

### What is it doing?

| Endpoint | Role needed | Returns |
|---|---|---|
| `GET /enif/status` | viewer | Loaded slots (model, port, PID, backend, preset, estimated and measured VRAM, request count), the scheduler queue, hardware, runtime, and whether `/v1` needs a key |
| `GET /enif/logs` | viewer | The last 250 requests |
| `GET /api/stats?range=24h` | viewer | Aggregated statistics (`24h`, `7d`, `30d` or `90d`) |
| `GET /api/events` | viewer | Server-sent event stream of everything the web UI shows |

```bash
curl -s -H "Authorization: Bearer $ENIF_API_KEY" http://gpu-server-1:1234/enif/status \
  | jq '.slots[] | {model_id, port, status, estimated_vram_bytes, measured_vram_bytes}'
```

`enif ps` prints the same slot list as a table. Both the request log and the queue live in memory and start empty after a restart.

### llama-server metrics

Enif starts every `llama-server` with `--metrics`, which turns on llama.cpp's Prometheus endpoint (tokens processed, request counts, KV cache use). Each model process listens on `127.0.0.1` on a port chosen at load time, so you can only read it on the server itself and the port changes with every load. Look the port up in `/enif/status` (or the output of `enif load`) and query it locally:

```bash
port=$(curl -s -H "Authorization: Bearer $ENIF_API_KEY" http://127.0.0.1:1234/enif/status \
  | jq -r '.slots[] | select(.model_id == "qwen3-30b-a3b") | .port')
curl -s "http://127.0.0.1:$port/metrics"
```

For long-term monitoring, the Statistics page and `/api/stats` are usually more practical than scraping per-process metrics.

## Usage statistics

Enif records every finished `/v1` request: model, client (account, key name or client address), the server or provider that answered, routing preset, endpoint, status, tokens, cache hits, latency and speed. Requests are folded into hourly totals and written to `<data folder>/usage/<UTC date>.json`:

- pending totals are written every minute and at shutdown;
- days older than 90 days are dropped from memory and deleted from disk; the retention period is fixed;
- the list of recent failures (the last 200) is kept in memory only.

The **Statistics** page shows the last 24 hours, 7, 30 or 90 days. Admins can delete all statistics with **Clear statistics** on that page or `DELETE /api/stats`. To keep statistics longer than 90 days, copy the daily files elsewhere before they expire.

## Backups

| What | Back up? | Why |
|---|---|---|
| `config.toml` | Yes | All settings, presets, providers, routing, cluster nodes. Contains secrets: store the backup securely. |
| `auth.json` | Yes | Accounts and API keys. Without it everyone needs new accounts and keys. |
| `usage/` | Optional | Statistics history |
| `vram-learned.json` | Optional | Measured GPU memory, rebuilt as models run |
| `scheduling.json` | Optional | Retains placement profiles and demand history across restarts |
| `models/` | Optional | Large; can be downloaded again. Back up models you cannot download again. |
| `runtime/` | No | Reinstall with `enif runtime install` (pin the build to get the same one) |
| `logs/`, `local-admin.token`, `update-check` | No | Recreated automatically |

On Linux and Windows without `ENIF_HOME`, remember that `config.toml` and the data folder are in different places. A consistent copy of `config.toml` and `auth.json` can be taken while the server runs, since both are written atomically. For a system install with all three optional history items present, use the following command. Omit any missing items.

```bash
sudo tar -czf enif-backup-$(date +%F).tar.gz -C /var/lib/enif config.toml auth.json usage vram-learned.json scheduling.json
```

To reset placement and prediction history, stop Enif before moving `scheduling.json` out of the data directory. Move `vram-learned.json` too if you want to reset measured memory estimates. Neither file holds the usage statistics in `usage/`.

To restore, stop the service, put the files back, make sure the service user owns them (`sudo chown enif:enif /var/lib/enif/config.toml /var/lib/enif/auth.json`) and start it again.

## Upgrading safely

1. **Read the release notes** (CHANGELOG) for changes that affect you.
2. **Back up** `config.toml` and `auth.json`. Enif adds new settings with their defaults when it reads an older file, but a backup lets you go back.
3. **Pick a quiet moment.** Restarting the server stops all loaded models; running requests are cut off and the next requests load models again.
4. **Upgrade** with the method that matches your install (see [Updating Enif](installation.md#updating-enif)). `install.sh update` swaps the binaries atomically and restarts the service.
5. **Check** `enif health`, `systemctl status enif` (or `docker ps`), and the log for warnings.

To go back to an older version, install it explicitly, or use the older image tag in Docker:

```bash
curl -fsSL https://raw.githubusercontent.com/rennerdo30/enif/main/install.sh | sudo sh -s -- --system --version v0.1.0 --no-runtime
```

Keep Enif and llama.cpp upgrades separate, so you know which one caused a change. Updating Enif never changes the installed llama.cpp build.

## Runtime pinning and rollback

On a server that should behave the same tomorrow as today, pin the llama.cpp build (**Hardware & Runtime → llama.cpp build**, or `runtime_build` in `config.toml`). Test a new build like this:

```bash
sudo -u enif ENIF_HOME=/var/lib/enif enif runtime install --build b13180   # install once, pin unchanged
# unload and load a model, run your checks
sudo -u enif ENIF_HOME=/var/lib/enif enif runtime rollback                 # if it misbehaves
```

Enif keeps the active and the previous build per backend, so a rollback is instant and needs no download. Already loaded models keep using the build they started with until they are unloaded; new loads use the active build. When you are happy with the new build, update the pin. Details are in [Installation](installation.md#pinning-a-build).

## Resource notes

- **Background work.** Enif polls hardware telemetry every 2 seconds. While models are loaded it measures each model process's real GPU memory every 6 seconds (with `nvidia-smi` on NVIDIA, and on Linux from the kernel's per-process GPU accounting for AMD and Intel) and saves the result to `vram-learned.json` when it changes noticeably.
- **Memory.** Besides the models themselves, Enif keeps only small in-memory buffers: the last 250 requests, the last 200 failures, 80 output lines per model, and the hourly statistics of the last 90 days.
- **GPU memory is released** when a model is unloaded: by request, when it has been idle longer than **Unload when idle** (`server.idle_ttl_secs`, default 1,800 seconds; `0` turns it off), when the scheduler needs room for another model, or when Enif stops. See [Scheduling](scheduling.md).
- **Ports.** Enif itself uses one port (1234 by default). Each loaded model adds one `llama-server` process on a random loopback port.
- **Disk.** Models dominate. Each backend keeps two llama.cpp builds. Logs are capped at 14 daily files; statistics at 90 daily files.
- **GPU access on Linux.** The system service user is added to the `video` and `render` groups so it can open GPU device nodes. If you run Enif as another user, make sure that user can access the GPU too.
- **Read-only home.** The systemd unit sets `ProtectHome=read-only`, so the service cannot write below `/home`. Put writable folders (models you download, the runtime) elsewhere.
