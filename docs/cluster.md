# Cluster: several GPU servers behind one address

This page shows how to combine several Enif servers so that clients use one address and each request runs on the server where it is cheapest to serve. Read it when one machine is no longer enough, when you want a second copy of a busy model, or when you want one entry point for GPU servers in different rooms or racks.

## How it works

One Enif server acts as the **master**. Clients talk only to the master's `/v1` API. The other servers are **workers**: ordinary Enif installs with their own GPUs, model library, scheduler and queue. The master:

- polls every worker every 3 seconds for its loaded models, queue and library;
- picks the best server for each request (this one or a worker) from that information;
- forwards the request to the chosen worker's `/v1` API with the worker's own model id, and streams the answer back.

Each worker keeps scheduling its own GPUs (loading, queueing, swapping, draining) exactly as described in [Scheduling and queueing](scheduling.md). The master never loads or unloads models on a worker directly; it only sends requests, and the worker loads on demand.

Routing presets and external providers are resolved on the master first; cluster routing then applies to each local model target. See [Providers and routing](providers-and-routing.md).

## Automatic model copies

<picture>
  <source media="(prefers-color-scheme: light)" srcset="images/cluster-light.webp">
  <img src="images/cluster.webp" alt="Example worker with GPU status and model copy selections on the master">
</picture>

Routing works without file transfers. To let a master send selected models, check the [worker permissions](security.md#model-imports-on-workers) first. The worker can receive files with its own cluster routing turned off.

1. On the worker, enable **Cluster → Accept model copies**. Its management API must be reachable. Use a dedicated Operator key on the master. Every Operator or Admin API key on that worker can import models while this is enabled.
2. On the master, enable cluster routing, add the worker and select base models under **Cluster → Automatic model copies**. Save the selection. Only select files you have permission to redistribute. Use HTTPS or a trusted private network. If using a reverse proxy, allow streaming uploads large enough for a full model.
3. Enif checks online workers about every ten seconds and sends one missing bundle at a time. The worker checks available space with 2 GiB left over, verifies each SHA-256 digest, validates the model ID and publishes the complete folder before rescanning. The next poll makes the model routable. Monitor the latest transfer on **Cluster**.

Copies include regular model files, shards and recognized companion files such as a vision projector. Configure presets, variants and runtimes on each machine. No credentials or runtime arguments travel with the bundle. A matching model ID is considered present. Replacing a file under the same ID does not update the worker. Removing a selection never deletes a worker's files. Failed transfers start from the beginning on a later attempt, normally after five minutes. A process crash can leave a hidden `.enif-incoming-*` directory that the model scanner ignores.

For headless operation, set `accept_replicas = true` under `[cluster]` on the worker and `replicate = ["org/repo/model-Q4_K_M"]` under the corresponding `[[cluster.nodes]]` on the master. Both settings are optional. Existing deployments continue routing across independent libraries.

## Setting up a cluster

The example uses a master `gpu-server-1` and a worker `gpu-server-2`. Repeat the worker steps for every additional worker.

### 1. Install Enif on every server

Install Enif on each machine as described in [Installation](installation.md) and either download the models each server should offer or configure automatic copies from the master. The servers do not need the same models or GPUs; the master only routes a request to servers that have the model.

Each worker must be reachable from the master. The Linux system install listens on all interfaces (`0.0.0.0`) by default. For a manual start, pass the address explicitly:

```bash
ENIF_HOME=/srv/enif enif serve --host 0.0.0.0 --port 1234
```

In the web UI this is **Settings → Gateway → Listen on → Network**.

Keep **Load models on request** on for the workers (Settings → Model scheduling). The master offers every model in a worker's library; with load-on-request off, a request routed to a model the worker has not loaded fails there with `404`.

### 2. Create an API key on each worker

On each worker, create the first admin account (see [Getting started](getting-started.md)) and then an API key with the **Operator** scope:

- Web UI: **Users & API keys → Create key**, scope *Operator*.
- Command line on the worker:

  ```bash
  enif apikey create cluster-master --scope operator
  # system install: run it as the service user
  sudo -u enif ENIF_HOME=/var/lib/enif enif apikey create cluster-master --scope operator
  ```

The key is printed once; copy it.

Why Operator: the master reads the worker's status and model list (which needs at least Viewer) and sends inference requests (which management keys may only do from the Operator role up). A Viewer key passes the connection test but every forwarded request fails with `403`. An *Inference only* key cannot read the status, so the node shows **Key rejected**. Without any key the worker refuses remote status requests, so a key is always required.

A key created in the web UI never grants more than the user who created it currently has; if that user is disabled or deleted, the key stops working and the node shows **Key rejected**. Keys created with `enif apikey create` on the server have no owner and keep their scope.

### 3. Add the worker on the master

On the master, open **Cluster** and choose **Add node**:

| Field | Example | Notes |
|---|---|---|
| Name | `gpu-server-2` | Unique; letters, digits, `-`, `_`, `.`, up to 48 characters. Shown in logs and statistics. |
| Address | `http://gpu-server-2:1234` | The worker's base URL, without `/v1`. `http` or `https`. |
| Worker API key | `enif_…` | The Operator key from step 2. |

**Test connection** checks the address and key and reports the worker's GPUs, total GPU memory and number of models. Then choose **Add node**.

### 4. Turn on load balancing

Still on the Cluster page:

- **Load-balance across nodes** turns cluster routing on. While it is off, the node list is kept but requests run on the master only, and the master stops polling the workers.
- **Also run models on this server** (on by default) makes the master itself a candidate. Turn it off when the master only routes, for example a small machine without a suitable GPU.

Both switches, adding and removing nodes, and pausing need the Admin role.

### Equivalent configuration

The cluster settings live in the master's `config.toml`:

```toml
[cluster]
enabled = true
serve_locally = true

[[cluster.nodes]]
name = "gpu-server-2"
url = "http://gpu-server-2:1234"
api_key = "enif_…"
enabled = true

[[cluster.nodes]]
name = "gpu-server-3"
url = "http://gpu-server-3:1234"
api_key = "enif_…"
enabled = true
```

`enabled = false` on a node pauses it (the **Pause** button): it stays configured but receives no requests. The same settings are available through the management API: `PUT /api/cluster`, `POST /api/cluster/nodes`, `PATCH` and `DELETE /api/cluster/nodes/<name>`, and `POST /api/cluster/test`. See [API reference](api.md).

## The Cluster page

The node table lists **This server** and every worker with:

| Column | Shows |
|---|---|
| Status | **Online**, **Offline** (with the last error), **Key rejected**, **Paused**, or **Connecting** before the first poll |
| GPUs | GPU models, e.g. `3× RTX 3090` |
| GPU memory | Used and total GPU memory |
| Loaded models | Loaded models (amber while loading or finishing requests) and how many models the server offers |
| Requests | Running and queued requests |
| Ping | Time the last status poll took |

When the master only routes, its own row is dimmed.

## How a node is chosen

For every request the master builds a list of candidates: each online, enabled worker whose library has the model, plus this server if **Also run models on this server** is on and the model is in its library. Model names are matched by exact id first, then by id or display name ignoring case; the request is forwarded with the id the chosen worker uses.

Each candidate gets a score. The lowest score wins; on a tie, the server with the lower ping wins (this server counts as 0 ms).

| Model state on the candidate | Base score |
|---|---|
| Loaded and ready | 0 |
| Loaded and ready, but already running 4 or more requests on this model | 2.5 |
| Loading | 1 |
| Not loaded, fits next to the loaded models | 2 |
| Finishing requests or unloading | 3 |
| Not loaded, needs a swap | 4 |

Added to the base score:

- **+0.35 for every running request** on the server (all models). For a worker, Enif takes the larger of two numbers: the running requests the worker reported at its last poll, and the requests the master is currently forwarding to it. The worker's own count already includes the master's forwards once its next poll arrives, so adding both would count them twice; taking the larger one still covers forwards sent since the last poll.
- **+1.0 for every queued request** on the server.
- **−1.5 conversation affinity bonus**, see [Conversation affinity](#conversation-affinity).

"Fits" means the server has a free model slot (`max_loaded_models`) and, with a known GPU memory budget, the model's estimated memory fits next to the loaded models (the same 95% budget the scheduler uses).

What this means in practice:

- A server that has the model loaded wins over one that is loading it, which wins over one where it fits, which wins over one that would have to swap.
- Traffic spreads out: running and especially queued requests make a server less attractive.
- **Busy replicas:** a ready model with 4 or more running requests is scored as busy. Example: `gpu-server-1` runs 4 requests on `qwen3-30b-a3b` (2.5 + 4 × 0.35 = 3.9), `gpu-server-2` is idle and the model fits there (2.0). The next request goes to `gpu-server-2`, which loads a second copy. With only 3 running requests (1.05) the first server keeps the traffic.

The threshold of 4 does not depend on the model's parallel slots. A model with fewer slots queues requests inside `llama-server` before the master considers it busy; see [Parallel slots](scheduling.md#parallel-slots-inside-llama-server).

The master's information about a worker is at most about 3 seconds old (the poll interval), which is why it also counts its own in-flight forwards.

## Conversation affinity

Coding agents and chat clients send the whole conversation with every turn. The server that answered the previous turn still holds that conversation in its prompt cache, so it only has to process the new text. Affinity sends follow-up turns back to that server.

- **Key.** A conversation is identified by the requested model name, the tool definitions, and all messages up to and including the first user message (normally the system prompt and the opening request). Later turns repeat these, so they get the same key. For plain `/v1/completions` requests, the first 4,096 characters of the prompt are the key. Requests without a user message or prompt (for example embeddings) have no key.
- **Bonus.** The server that last served the key gets −1.5 on its score, but only while it still has the model loaded and ready. That is worth about four running requests or one and a half queued ones: a follow-up turn stays on its server unless that server is clearly busier.
- **TTL.** The link expires 15 minutes after the conversation's last turn. Every served turn renews it. The master remembers up to 8,192 conversations and drops the oldest beyond that.

Affinity also applies to this server when it serves locally. It only helps if the client keeps the beginning of its prompt stable; a system prompt that changes on every request breaks both the key and the cache. See [Clients](clients.md#prompt-caching-tips).

## Failover and health

- **Health polling.** Every 3 seconds the master fetches each enabled worker's `/enif/status` and `/enif/models` with its key (4-second timeout). A worker that answers is **Online**; a connection failure or timeout marks it **Offline**; `401` or `403` marks it **Key rejected**. Offline workers keep being polled and return to **Online** by themselves.
- **Failover.** If the master cannot reach the chosen worker when it forwards a request (connection refused, timeout), it marks the worker offline until the next successful poll and sends the request to the next best server. It tries up to two other servers this way. After that, a routing preset moves on to its next target; without a preset the client gets `502`.
- Failover covers connection failures only. If the worker answers with an HTTP error (for example `503` because its queue timed out), that answer counts as the result. Within a routing preset, retryable errors such as `429`, `503` or `404` move on to the preset's next target.
- Failover happens before the response starts. A stream that breaks halfway is not retried.
- If no online server offers the model and the master does not serve locally, the client gets `503` with `No online cluster node offers model '<name>'.`

Requests without a model name or with `default` stay on the master. Enif picks the most recently used ready model for that task, excluding models loaded only for a prediction or idle check. Name a model explicitly to use a worker.

## Models in `/v1/models`

`/v1/models` on the master lists the master's own models first, then every model that online workers offer and the master does not, with `"enif_state": "cluster"` and the servers that have it:

```json
{
  "id": "qwen3-30b-a3b",
  "object": "model",
  "owned_by": "enif",
  "enif_state": "cluster",
  "enif_nodes": ["gpu-server-2", "gpu-server-3"]
}
```

Routing presets and provider models configured on the master follow. Presets and providers configured on a worker are not visible through the master; configure them on the master.

## Logs and statistics

- The **Live requests** table on the master has a **Node** column with the worker that served each request, or **This server**.
- The **Statistics** page breaks requests down **By server** (this server, each worker, each provider).
- Each worker also records the requests it served in its own logs and statistics, with the master's key name as the client.

## Serving locally or routing only

| Setup | Also run models on this server | Use when |
|---|---|---|
| Master with GPUs | On | The master is a GPU server like the others. It competes on the same scores; on a tie it wins because its ping counts as 0 ms. |
| Routing-only master | Off | The master is a small machine or VM. It needs no GPU and no models; it only routes, and fails with `503` when no worker offers a model. |

A routing-only master is also a good place for routing presets and external providers, because those run on the master in either setup.

## Automatic worker registration, remote conversion and RPC VRAM merging

- **Self-registration (`POST /api/cluster/register`):** Cloud workers on a private network (for example RunPod Instant Clusters over `ens1`) can register themselves with the primary instead of requiring manual **Add node** steps. Enable **Allow worker self-registration** under **Cluster** (or `allow_worker_registration = true` under `[cluster]` / `ENIF_CLUSTER_ALLOW_REGISTER=true`). See [Cloud deployment](cloud-deployment.md#4-instant-clusters-private-ens1-network).
- **Remote model conversion:** When cluster mode is on, **Models → Convert** lets you target any online worker node (each node reports its installed converter tools as capability chips on the Cluster page). The master forwards conversion, planning, cancellation and tool-install calls using `?node=<worker>`.
- **Combining VRAM across machines (`enif rpc-worker`):** To run a single model larger than any one machine's GPUs, start secondary machines with `enif rpc-worker --host <private-ip> --port 50052` (`ENIF_MODE=rpc-worker` in Docker) and attach them via `rpc_servers` in the primary's load preset (or `ENIF_RPC_SERVERS`). Keep RPC workers strictly on a private network or VPN; never expose port `50052` publicly.

## Security

- Traffic between master and workers carries prompts, answers and the worker key in plain text unless you use HTTPS. Keep workers on a private network or VPN, or put a TLS reverse proxy in front of each worker and use `https://` node addresses. See [Security](security.md).
- Firewall each worker's port so that only the master (and your admins) can reach it.
- The worker key has the Operator role on that worker: besides inference it can load and unload models and start downloads there. Create a dedicated key per master, name it after the master, and revoke it on the worker if the master is retired or compromised.
- Worker keys are stored in the master's `config.toml` (owner-only file permissions on Linux) and are never returned by the management API.
- Clients need only an *Inference only* key on the master. They never need the worker keys.
