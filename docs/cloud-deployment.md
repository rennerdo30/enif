# Cloud deployment

This guide covers running Enif on GPU cloud providers using the published container images and the ready-to-deploy templates under [`deploy/`](../deploy/).

## Container images

| Tag | Platforms | Purpose |
|---|---|---|
| `ghcr.io/rennerdo30/enif:cuda` | `linux/amd64` | NVIDIA GPUs (CUDA 12.9 runtime) |
| `ghcr.io/rennerdo30/enif:rocm` | `linux/amd64` | AMD GPUs (downloads the ROCm `llama.cpp` runtime on first start) |
| `ghcr.io/rennerdo30/enif:cpu` / `:latest` | `linux/amd64`, `linux/arm64` | CPU-only servers and routing-only cluster primaries |
| `ghcr.io/rennerdo30/enif:runpod-serverless` | `linux/amd64` | RunPod Queue-Based Serverless worker (CUDA + Python handler) |

Pin a version tag (for example `ghcr.io/rennerdo30/enif:0.2.0-cuda`) in production.

## Common bootstrap environment variables

All container modes share these optional environment variables:

| Variable | Meaning |
|---|---|
| `ENIF_MODE` | `serve` (default), `runpod-lb`, `runpod-serverless`, or `rpc-worker` |
| `ENIF_HOME` | Data directory (default `/var/lib/enif`; auto-switches to `/workspace/enif` on RunPod pods when `/workspace` is writable) |
| `ENIF_AUTO_RUNTIME` | `cuda`, `rocm`, `vulkan`, `cpu`, or `off` (installs `llama.cpp` into `ENIF_HOME` on first start) |
| `ENIF_BOOTSTRAP_ADMIN_USER` | Initial admin username when `auth.json` does not exist yet |
| `ENIF_BOOTSTRAP_ADMIN_PASSWORD` | Initial admin password (use a long random value) |
| `ENIF_BOOTSTRAP_API_KEY` | Optional API key protecting `/v1` and authenticating the serverless handler |
| `ENIF_BOOTSTRAP_MODELS` | Optional models to download during startup |
| `ENIF_PRELOAD_MODEL` | Optional model ID to preload before readiness reports HTTP `200` |
| `HF_TOKEN` | Optional Hugging Face token for gated repositories |

## RunPod

Enif supports all four RunPod deployment patterns.

### 1. GPU Pod

Template: [`deploy/runpod/pod-template.json`](../deploy/runpod/pod-template.json)

- Uses `ghcr.io/rennerdo30/enif:cuda`, exposes `1234/http`, and mounts `/workspace`.
- When `RUNPOD_POD_ID` is set and `/workspace` is writable (and `ENIF_HOME` is unset or still `/var/lib/enif`), the entrypoint automatically sets `ENIF_HOME=/workspace/enif` so downloaded models, runtimes, config, and accounts persist across pod restarts.
- Open the exposed port `1234` URL to access the web UI and OpenAI-compatible `/v1` API.

### 2. Load-Balancing Serverless

Template: [`deploy/runpod/serverless-lb-template.json`](../deploy/runpod/serverless-lb-template.json)

- Sets `ENIF_MODE=runpod-lb`, `PORT=8000`, and `PORT_HEALTH=8000`.
- `enif serve` listens on `0.0.0.0:${PORT:-80}` and reads `PORT_HEALTH` directly.
- Configure the RunPod health check path to `GET /ping`:
  - returns HTTP **`204`** while starting up or preloading `ENIF_PRELOAD_MODEL`;
  - returns HTTP **`200`** once the server is ready to accept traffic;
  - returns HTTP **`503`** if startup/preload failed.

### 3. Queue-Based Serverless

Template: [`deploy/runpod/serverless-queue-template.json`](../deploy/runpod/serverless-queue-template.json)

- Uses `ghcr.io/rennerdo30/enif:runpod-serverless` (`ENIF_MODE=runpod-serverless`).
- The entrypoint starts `enif serve` on loopback (`127.0.0.1:${ENIF_INTERNAL_PORT:-1234}`), polls `GET /ping` until it returns HTTP `200` (failing fast on `503` or process exit), and then starts the Python RunPod handler (`/usr/local/bin/enif-runpod-handler.py`).
- Accepted job inputs:
  - `openai_route` (default `"/v1/chat/completions"`), allowlisted to `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, `/v1/rerank`, and `/v1/responses`. Any other path is rejected.
  - `openai_input`: JSON object forwarded to that route (optional for `GET /v1/models`). If omitted and `job.input` directly contains `messages`, `prompt`, or `input`, it is forwarded directly.
- Streaming requests (`"stream": true`) yield decoded SSE lines via an async generator (`return_aggregate_stream: True`).
- Set `ENIF_SERVERLESS_CONCURRENCY` (default `1`) to control concurrent jobs per worker.
- Note: some RunPod volume mounts are owned by `root`; if UID `1000` cannot write to `/workspace`, override the container user or point `ENIF_HOME` at a writable directory.

### 4. Instant Clusters (private `ens1` network)

Helpers: [`deploy/runpod/instant-cluster.sh`](../deploy/runpod/instant-cluster.sh) and [`deploy/runpod/instant-cluster-compose.yml`](../deploy/runpod/instant-cluster-compose.yml).

`instant-cluster.sh` reads `PRIMARY_ADDR`, `NODE_RANK`, `NODE_ADDR`, and `NUM_NODES` and supports two modes via `ENIF_INSTANT_CLUSTER_MODE`:

- **`cluster` (default — independent servers behind one address):**
  Rank 0 runs the primary `enif serve` (automatically enabling cluster mode and worker registration). Ranks `1..N-1` run `enif serve` and automatically self-register with the primary via `POST /api/cluster/register` (with backoff) over `ens1`. Set `ENIF_CLUSTER_API_KEY` (an Operator API key) on all nodes.
- **`rpc` (merged VRAM for one large model):**
  Rank 0 runs `enif serve`. Ranks `1..N-1` run `enif rpc-worker` (`ENIF_MODE=rpc-worker`, default port `50052`, optional `ENIF_RPC_MEM_MIB`) bound to `NODE_ADDR` on `ens1`. Configure the primary with the worker `ip:port` list to split a single model's layers and VRAM across all nodes.

## Combining multiple pods: cluster routing vs. `--rpc`

| Approach | Best for | Trade-off |
|---|---|---|
| **Cluster routing** (`POST /api/cluster/register` or [Cluster](cluster.md)) | High throughput, multiple concurrent requests, fault isolation, heterogeneous models | Each pod must fit the model it serves in its own VRAM |
| **RPC VRAM merging** (`enif rpc-worker`, port `50052`) | Serving a single model that is too large for one pod's GPUs | Lower tokens/sec due to network latency between nodes; requires a fast private link such as `ens1` |

## Vast.ai

Template: [`deploy/vastai/template.json`](../deploy/vastai/template.json)

- Uses `ghcr.io/rennerdo30/enif:cuda`, exposes port `1234`, and mounts `/var/lib/enif`.
- Set `ENIF_BOOTSTRAP_ADMIN_PASSWORD` and `ENIF_BOOTSTRAP_API_KEY` in the instance environment before exposing port `1234`.

## Modal (scale-to-zero)

Template: [`deploy/modal/modal_app.py`](../deploy/modal/modal_app.py)

Deploy with:

```bash
modal deploy deploy/modal/modal_app.py
```

- Wraps `ghcr.io/rennerdo30/enif:cuda` with a persistent `modal.Volume` mounted at `/var/lib/enif`.
- Select GPU type with `ENIF_MODAL_GPU` (default `L40S`) and idle timeout with `ENIF_MODAL_SCALEDOWN_WINDOW` (default `300` seconds).
- Store secrets (`ENIF_BOOTSTRAP_ADMIN_PASSWORD`, `ENIF_BOOTSTRAP_API_KEY`, `HF_TOKEN`) in a Modal Secret named `enif-env`.

## Lambda Labs

Template: [`deploy/lambda/docker-compose.yml`](../deploy/lambda/docker-compose.yml)

```bash
export ENIF_BOOTSTRAP_ADMIN_PASSWORD='change-me-long-password'
export ENIF_BOOTSTRAP_API_KEY='enif-change-me'
docker compose -f deploy/lambda/docker-compose.yml up -d
```

Place a TLS reverse proxy (Caddy, nginx, or Traefik) in front of port `1234` before exposing the instance publicly.

## Generic Docker and Kubernetes

- Mount a persistent volume at `/var/lib/enif` (`ENIF_HOME`) so models, runtimes, config, and accounts survive restarts.
- Use `GET /health` for basic liveness probes and `GET /ping` for readiness probes when preloading models (`204` while loading, `200` when ready, `503` on failure).
- For CPU-only routing primaries, use `ghcr.io/rennerdo30/enif:cpu`.

## Security checklist

- **Never expose `enif rpc-worker` (default port `50052`) to the public internet.** `llama.cpp` RPC has no authentication or encryption — bind it strictly to a private network, VPN, or cluster interface (`ens1`).
- **Always set `ENIF_BOOTSTRAP_ADMIN_PASSWORD` and `ENIF_BOOTSTRAP_API_KEY`** on cloud instances reachable outside localhost.
- **Terminate TLS** at a reverse proxy or your cloud provider's load balancer in front of `/v1`, `/api`, and the web UI.
- **Keep registration keys and `HF_TOKEN` in platform secret stores**, never in checked-in template files.
