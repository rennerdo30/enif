# Development

This page is for people who build Enif from source or change it: toolchain and build commands, the workspace layout, how the pieces fit together at run time, tests and lints, CI and the release process, and the conventions the project follows.

## Building from source

### Requirements

| Tool | Version | Notes |
|---|---|---|
| Rust | pinned in `rust-toolchain.toml` (currently `1.99.1`, with `clippy` and `rustfmt`) | `rustup` installs it automatically the first time you run `cargo` in the repository. The minimum supported version is `rust-version = "1.99"` in `Cargo.toml`. |
| Node.js | 26 (as used by CI) | Only needed to build the web UI. |
| Linux CLI and server | `build-essential pkg-config` on Ubuntu 22.04, Debian 12 or newer | ONNX Runtime is loaded dynamically at run time (not linked into the binary). |
| Linux desktop build | `build-essential pkg-config libx11-dev libxkbcommon-dev libwayland-dev libgl1-mesa-dev` (Debian/Ubuntu names) | Only `enif-gui` needs the desktop libraries. |
| Windows | the MSVC Rust toolchain | `enif-gui` embeds its icon through a Windows resource file at build time. |

The workspace uses Rust edition 2024 and resolver 3.

### Build the web UI first

The web UI is a React, Vite, TypeScript and Tailwind app in `web/`. The server embeds `web/dist/` into the binary with `rust-embed`, so build it before you build release binaries:

```bash
cd web
npm ci
npm run build      # runs `tsc --noEmit`, then `vite build` into web/dist
cd ..
```

If `web/dist` is missing, the Rust build still succeeds (`allow_missing`), and the server answers browser requests with an *"Enif web UI not built"* page while `/v1` works normally. Release builds embed the files at compile time, so rebuild the Rust binary after changing the web UI. In debug builds `rust-embed` reads the files from `web/dist` at run time, so a fresh `npm run build` shows up after a browser reload.

### Build and run the binaries

The workspace produces two binaries:

| Package | Binary | What it is |
|---|---|---|
| `enif-cli` | `enif` | Headless server (`enif serve`) and the command-line client. This is the only binary in the Linux server archives and container images. |
| `enif-gui` | `enif-gui` | The desktop app with an embedded server. It starts `enif onnx-serve` for ONNX models. |

For ONNX support in the desktop app, build both packages with the same profile. The app looks for `enif` next to `enif-gui` first, then on `PATH`.

```bash
# Headless server with the web UI
cargo run -p enif-cli --release -- serve

# Desktop app
cargo run -p enif-gui --release

# Release binaries, as CI builds them
cargo build --release --locked -p enif-gui -p enif-cli
```

Helper scripts wrap the same commands: `./scripts/run.sh [--release] [cli <args>]` on Linux and macOS, and `scripts\run.bat` or `.\scripts\run.ps1 [-Release] [cli <args>]` on Windows. Without `cli` they start the desktop app; `./scripts/run.sh --release cli serve` starts the server.

To keep a development instance away from your normal settings, models and accounts, point `ENIF_HOME` at a scratch directory:

```bash
ENIF_HOME=/tmp/enif-dev cargo run -p enif-cli -- serve --port 1240
```

### Cargo features and profiles

There are no optional features for normal builds. The only feature is `screenshots` on `enif-gui`, which enables the headless screenshot harness (see [Tests and lints](#tests-and-lints)); it is never used in release builds.

| Profile | Settings |
|---|---|
| `dev` | Line tables only for workspace crates; dependencies are built with `opt-level = 2` and no debug info, so debug builds of Enif still run models and the UI at a usable speed. |
| `release` | Thin LTO, one codegen unit, stripped symbols, `panic = "unwind"`. |

Local build settings such as a shared target directory, job count or `sccache` belong in `.cargo/config.toml`, which is gitignored. Start from `.cargo/config.example.toml`.

### Working on the web UI

`npm run dev` in `web/` serves the UI with hot reload on `http://127.0.0.1:5173` and proxies `/api` and `/v1` to a running Enif server, `http://127.0.0.1:1234` by default:

```bash
# Terminal 1
cargo run -p enif-cli -- serve

# Terminal 2
cd web
ENIF_DEV_TARGET=http://127.0.0.1:1234 npm run dev
```

`npm run typecheck` runs the TypeScript checker on its own.

## Workspace layout

| Path | Contents |
|---|---|
| `crates/enif-core` | Configuration (`AppConfig`, load presets, auth, cluster, provider and routing settings) and its persistence, the pure-Rust GGUF metadata parser, the local model scanner and variants, and the VRAM fit estimator and MoE offload planner. |
| `crates/enif-hw` | Cross-platform detection and live telemetry of GPUs, VRAM, RAM and CPU, per-process GPU memory measurement, and the recommended accelerator backend. |
| `crates/enif-hf` | Hugging Face Hub search, GGUF file grouping (multi-part files, vision projectors) and the resumable, SHA-256 verified download manager. |
| `crates/enif-runtime` | The llama.cpp side: installing and versioning official `llama-server` builds (`installer`), building launch arguments and environment from a preset (`backend`), supervising one `llama-server` process per loaded model (`manager`), and the request scheduler and model-swap queue (`scheduler`). |
| `crates/enif-server` | The HTTP server: the OpenAI-compatible gateway (`/v1`), the management API (`/api`) and event stream, authentication, cluster mode, external providers and protocol translation, usage statistics, auto-tune, the embedded web UI, and the shared `Controller`. |
| `crates/enif-update` | GitHub Releases discovery, SemVer ordering, update channels and `SHA256SUMS.txt` verification for in-app updates. |
| `crates/enif-cli` | The `enif` binary: `serve`, the client commands (`ls`, `ps`, `load`, `unload`, `tune`, `search`, `pull`, `hw`, `runtime`, `health`), offline account and API key management (`user`, `apikey`) and `service` (systemd and launchd). |
| `crates/enif-gui` | The `eframe`/`egui` desktop app, its design system and widgets, the Windows 11 window frame, the in-app updater and the screenshot harness. |
| `web/` | The browser management UI. User-facing text is in `web/src/i18n.ts`. |
| `installer/enif.nsi` | The per-user Windows setup (NSIS). |
| `scripts/` | Run helpers, Windows packaging (`package.ps1`, `fetch-nsis.ps1`) and the CI-only installer test. |
| `install.sh`, `Dockerfile`, `docker-compose.yml`, `docker/` | Linux installer, container images and example deployment. |
| `website/` | The project website, deployed to GitHub Pages. |
| `docs/` | This documentation. |

Dependency direction: `enif-core` is the base; `enif-hw` and `enif-hf` build on it, `enif-runtime` on `enif-core` and `enif-hw`; `enif-server` uses all of them; `enif-cli` and `enif-gui` sit on top (`enif-gui` also uses `enif-update`).

## Architecture

### One controller, three front ends

`enif_server::Controller` (in `control.rs`) is the management layer shared by the desktop app, `enif serve` and the web API. It owns:

- the gateway lifecycle (`start_gateway`, `stop_gateway`, `restart_gateway_soon`),
- the model library (scan, rescan, import, variants) and load presets,
- the runtime installs and the download manager,
- hardware telemetry,
- the auto-tuner,
- an event broadcast channel.

`enif serve` creates a `Controller`, starts background tasks and the gateway, and prints the endpoint and the first-run setup token. The desktop app creates the same `Controller` on a background Tokio runtime (`enif-gui/src/backend.rs`) and translates its events into UI updates. The web UI talks to the `Controller` through the management API.

A telemetry loop runs every 2 seconds. It refreshes hardware, measures per-process GPU memory every third tick, writes usage statistics every 30 ticks (one minute), and publishes changes as `ControlEvent`s: `gateway`, `hardware`, `runtime`, `runtime_install`, `models`, `slots`, `scheduler`, `logs`, `downloads`, `cluster`, `config_changed`, `toast` and `model_load_finished`. The web UI gets the full state once from `GET /api/state` and then applies these events from the server-sent event stream at `GET /api/events`.

Configuration changes go through `Controller::update_config`, which writes `config.toml` (unless the controller was created with `persist_config: false`, as tests do), applies the new settings and emits `config_changed`.

### `ServerState`

`ServerState` (in `gateway.rs`) is the state every request handler sees: the configuration behind a lock, the model library, the `RuntimeManager`, the `Scheduler`, the latest hardware snapshot, a shared HTTP client, the in-memory request log (last 250 entries) with its broadcast channel, the idle timeout, the `AuthService`, the `ClusterManager` and the `UsageStore`. The `Controller` wraps one `ServerState` and hands clones of it to the gateway.

### HTTP routes

`build_router` in `lib.rs` merges three route groups on one listener:

| Prefix | Module | Auth |
|---|---|---|
| `/v1/*` (`models`, `chat/completions`, `completions`, `embeddings`, `responses`, `messages`, `messages/count_tokens`) | `gateway.rs` | `inference_auth_middleware`: API keys, sessions or open access, depending on settings. Optional CORS layer. |
| `/enif/*` and `/health` | `gateway.rs` | `control_auth_middleware`: viewer for `GET`, operator otherwise. Used by the CLI and by cluster masters polling workers. |
| `/api/*` and the web UI | `api.rs`, `web.rs` | Each handler calls `p.require(Role::…)` itself. Only mounted when `web.enabled` is true. |

### The path of a `/v1` request

1. **Authentication.** `inference_auth_middleware` resolves the caller (API key, session with CSRF token, proxy identity), decides whether a key is required, and records the client name used in statistics.
2. **Forwarding.** `forward::run` (in `forward.rs`) converts the request into Enif's canonical OpenAI chat format, matches it against routing presets (aliases and rules) and builds an ordered target list.
3. **Targets.** Each target is tried in turn until one answers:
   - A provider model (`provider/model`) goes through `try_provider`, which translates to the Anthropic Messages or Gemini API where needed (`translate/`).
   - Anything else goes through `try_enif` and `resolve_upstream`. With cluster mode on, `ClusterManager` scores this server and the worker nodes (model loaded, loading, fits, needs a swap, plus load and conversation affinity) and picks one. A worker is called over HTTP with its operator key; a failed node is marked and the next one tried.
   - For this server, the `Scheduler` admits the request to a loaded model as an in-flight lease, or queues it and swaps models when capacity runs out. The `RuntimeManager` starts or stops `llama-server` processes as the scheduler decides, and the request is proxied to the chosen process's local port.
4. **Response.** Responses and streams are translated back to the client's protocol (bytes pass through unchanged when both sides speak the same protocol). The lease is held until the response finishes.
5. **Accounting.** The request is added to the live request log and folded into the hourly usage aggregates (`usage.rs`), which are written to `<data dir>/usage` as one JSON file per UTC day.

The scheduling policy is documented at the top of `enif-runtime/src/scheduler.rs` and for users in [Scheduling](scheduling.md).

### Runtime manager and model processes

`RuntimeManager` keeps one slot per loaded model: its preset, port, process, planned and measured GPU memory, and status. Launch arguments come from `LlamaServerBackend` in `backend.rs`, which turns a `LoadPreset` plus the model's GGUF metadata into `llama-server` flags and environment, including the MoE offload plan and speculative decoding limits. `child_guard.rs` ties model processes to the Enif process: a Windows job object with kill-on-close, and `PR_SET_PDEATHSIG` on Linux, so a crash never leaves processes holding VRAM.

### Authentication

`auth/` implements sign-in and authorization for both the management API and `/v1`:

- local accounts with Argon2id password hashes, sessions in a cookie with a per-session CSRF token (sent as `X-CSRF-Token` on writes),
- OpenID Connect single sign-on (`auth/oidc.rs`) with group-to-role mapping,
- identity headers from trusted reverse proxies,
- API keys (`enif_…`) as `Authorization: Bearer` or `x-api-key`, with scopes that never exceed the creating user's current role,
- the first-run rules: loopback trust before the first account exists, and a one-time setup token for remote setup,
- a local admin token in `<data dir>/local-admin.token` that the CLI uses on the same machine.

Accounts, sessions and keys are stored in `<data dir>/auth.json`. The user-facing side is in [Security](security.md).

### Web UI embedding

`web.rs` serves the embedded `web/dist` files. Unknown paths outside `/api`, `/v1` and `/enif` return `index.html`, so client-side routes such as `/models` work on reload. Hashed files under `assets/` are cached for a year; `index.html` is sent with a strict Content Security Policy and framing protection.

On the client side, `web/src/state.ts` holds the TanStack Query cache and the event stream, `router.ts` maps paths to pages, `components/Shell.tsx` is the layout, and each page is a file in `web/src/views/`.

## Tests and lints

Run what CI runs, but scope it to what you changed while you work:

```bash
# Lints, as in CI (warnings fail the build)
cargo clippy --workspace --all-targets --locked -- -D warnings

# Tests for one crate, or one test by name
cargo test -p enif-core
cargo test -p enif-server gateway_auth_and_management_api_work_end_to_end

# All tests, as in CI
cargo test --workspace --locked

# Formatting (rustfmt.toml sets edition 2024)
cargo fmt --all

# Web UI: type check and production build
cd web && npm run build
```

CI runs `cargo fmt --all --check` and fails on unformatted code, so run `cargo fmt --all` before you push.

Tests live next to the code in `#[cfg(test)]` modules. `enif-server/src/lib.rs` has end-to-end tests that start a real gateway on an ephemeral port with a temporary auth store and `persist_config: false`, so they never touch your configuration.

**Desktop screenshots.** The `screenshots` feature renders every desktop screen offscreen to PNG files for visual review:

```bash
ENIF_SCREENSHOT_DIR=./screenshots cargo test -p enif-gui --features screenshots render_all_screenshots -- --ignored --nocapture
```

**Licences.** `cargo deny check licenses` checks dependencies against the allow list in `deny.toml` (MIT, Apache-2.0, `Apache-2.0 WITH LLVM-exception`, BSD and other permissive licences; keep it in step with the `accepted` list in `about.toml`). Release builds generate `THIRD-PARTY-NOTICES.txt` with `cargo about` from `about.toml` and `about.hbs`.

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and on pull requests:

| Job | What it does |
|---|---|
| `test` | `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings` and `cargo test --workspace --locked` on Windows, Ubuntu and macOS, with `sccache`. |
| `web` | `npm ci`, `npm audit --omit=dev --audit-level=high`, and `npm run build`. |
| `installer` | `shellcheck` on `install.sh` and `docker/entrypoint.sh`, then installs, updates and uninstalls a stub archive with `install.sh` in user mode. |
| `deny` | `cargo deny check licenses`. |

`.github/workflows/pages.yml` deploys `website/` to GitHub Pages when files under `website/` change on `main`.

## Release process

Releases are built by `.github/workflows/release.yml` from a version tag. The release workflow does not run the unit tests or lints; those run in `ci.yml` on every push, so make sure CI is green on the commit you tag. The release workflow itself only runs a lifecycle test of the Windows setup (install, update and uninstall, see the table below).

1. **Bump the version** in `[workspace.package]` in `Cargo.toml` (all crates inherit it), and let Cargo update `Cargo.lock`.
2. **Write the changelog.** Move the entries under `## Unreleased` in `CHANGELOG.md` to a heading with the exact version, for example `## 0.1.0-beta.5`. The workflow copies that section into the release notes.
3. **Tag and push.** Commit, then push a tag `v<version>` (for example `v0.1.0-beta.5`). The tag must equal `v` plus the workspace version, or the build stops. Tags with a `-` become prereleases.
4. **Let the workflow build.** It produces:

   | Artifact | Built on |
   |---|---|
   | `enif-<v>-setup.exe`, `enif-<v>-windows-x64.zip` | Windows; packaged with NSIS 3.13 by `scripts/package.ps1`, then installed, updated and uninstalled by `scripts/test-installer.ps1` |
   | `enif-<v>-macos-aarch64.tar.gz` | macOS (desktop app and CLI) |
   | `enif-<v>-linux-x86_64.tar.gz` | Ubuntu 22.04 container (glibc 2.35), desktop app and CLI |
   | `enif-<v>-linux-x86_64-server.tar.gz`, `enif-<v>-linux-aarch64-server.tar.gz` | Ubuntu 22.04 containers (glibc 2.35), `enif` only |
   | `SHA256SUMS.txt` | Checksums of every archive and the setup |

   Native Linux releases target glibc 2.35 or newer (Ubuntu 22.04+, Debian 12+). Older distributions can run the server using [Docker](installation.md#docker).

   Every package contains the licence and `THIRD-PARTY-NOTICES.txt`, and the web UI is built and embedded in each.
5. **Container images.** The `docker` job builds images from the native Linux server binaries (`ENIF_BIN=prebuilt`) and pushes them to GitHub Container Registry as soon as they are built: `ghcr.io/<owner>/enif:<v>-cuda` (amd64) and `:<v>-cpu` (amd64 and arm64). Stable releases also move the `:cuda`, `:cpu` and `:latest` tags.
6. **Publish the draft.** The `draft` job creates (or refreshes) a draft GitHub release with all artifacts, the changelog section and install notes. Review it and publish it by hand. In-app updates ignore drafts, and only releases with both the Windows setup and `SHA256SUMS.txt` are offered.

To rebuild an existing tag, run the workflow manually (`workflow_dispatch`) with the tag name. Once a release is published, the workflow refuses to change it.

To build the Windows packages locally, run `scripts\package.ps1` (or `scripts\package.bat`) with `-MakeNsis <path to makensis.exe>` or `ENIF_MAKENSIS`; output goes to `artifacts/installer/`. `scripts/test-installer.ps1` installs into the current user profile and refuses to run outside GitHub Actions.

To build a container image yourself:

```bash
docker build --target cuda -t enif:cuda .   # NVIDIA, compiles enif inside the build
docker build --target cpu  -t enif:cpu  .
```

## Contributing conventions

- **Scope.** Enif is about local OpenAI-compatible model hosting, not a chat app. Keep features generic: no settings or wording tailored to one deployment, and headless Linux servers are first-class.
- **Commits.** One short sentence in the imperative that says what changes for users, for example *"Add enif tune to run, follow and apply auto-tune from the command line"*. No type prefixes.
- **Changelog.** Add a bullet under `## Unreleased` for user-visible changes, starting with **New:**, **Changed:** or **Fixed:** and a short bold summary.
- **User-facing text in the web UI** lives in `web/src/i18n.ts` and is used through `t('key', { vars })`. Use placeholders instead of string concatenation, `{ one, other }` entries for plurals, and the `format*` helpers (`formatNumber`, `formatBytes`, `formatDuration`, `formatDate`, …) for locale-aware numbers and dates. English is the only shipped language.
- **No magic numbers.** Give limits, timeouts and thresholds a named constant with a short comment, as the existing code does (`MAX_REQUEST_LOGS`, `TELEMETRY_INTERVAL`, `CACHE_HIT_WARN`).
- **Permissions.** Every new management handler calls `p.require(Role::…)` with the lowest role that makes sense; the UI hides controls with `useCan(...)`, but the server is the authority.
- **Errors and logging.** Return errors with context (`thiserror` types, messages a user can act on) instead of panicking, and log with `tracing` at a suitable level.
- **Dependencies.** Only permissively licensed crates and packages (see `deny.toml`). Web dependencies are pinned to exact versions in `package.json`.
- **Repository hygiene.** No secrets, machine-specific paths or personal configuration in tracked files (`.cargo/config.toml` stays local), and no third-party trademarks, brand strings or copied assets in the source or UI.
- **Visual changes.** Check the desktop app with the screenshot harness and the web UI in both themes and at the three text sizes before you hand in a UI change: key information first, no truncated text, no clipped or overflowing elements.
- **Documentation.** Update the pages in `docs/` when you add or change a flag, setting, endpoint or behaviour.
