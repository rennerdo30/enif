# Enif repository rules

Read `E:/Development/AGENTS.md` first; it wins over anything here unless this file is stricter.

- **Product:** cross-platform (Windows, Linux, macOS) server-first desktop UI + web UI + CLI in Rust for hosting and managing local AI models (classic LM Studio 0.2.x / early 0.3.x parity — **local OpenAI-compatible hosting is the focus, NOT chat**). Generic product, not tailored to one deployment: headless Linux servers are first-class (`install.sh`, systemd, Docker, accounts/OIDC).
- **Web UI:** `web/` (React + Vite + TypeScript + Tailwind, exact-pinned latest versions) is embedded into the binaries via `rust-embed`; run `npm ci && npm run build` in `web/` before release builds. User-facing text lives in `web/src/i18n.ts`. The desktop app and web UI share the `enif_server::Controller`.
- **License:** MIT; only permissively licensed dependencies.
- **Public-ready hygiene from day one:** no secrets, machine paths, or owner-PC config in tracked files (`.cargo/config.toml` is local and gitignored; template in `.cargo/config.example.toml`); no third-party trademarks, copied assets, or brand strings in source/UI.
- **Identity:** commit only as `rennerdo30` (`9086097+rennerdo30@users.noreply.github.com`). No AI trailers or `Co-Authored-By`.
- **Repository & CI:** planned public at `https://github.com/rennerdo30/enif` (creating the remote repo and any release need owner approval). Use GitHub-hosted CI runners.
- **Build & cache hygiene:** primary checkout uses `E:/Development/_cache/cargo-target/enif` via local `.cargo/config.toml` (`-j 8`, shared `sccache`). Throwaway parallel worktrees use worktree-local `.target` or the fixed pool `E:/Development/_cache/ct/slot-1..slot-8` (`CARGO_INCREMENTAL=0`), never unbounded named target dirs.
- **Paths & home:** always write `E:` paths; never create loose files/folders in `C:/Users/renne/`.
- **Quality:** visually inspect GUI screenshots across the full app before handoff (no slop, 1-second information hierarchy, zero truncation).
