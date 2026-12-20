#!/bin/sh
# Helper script for launching Enif across a RunPod Instant Cluster (private `ens1` network).
#
# Required environment variables (provided by RunPod Instant Clusters):
#   PRIMARY_ADDR   Private IP/hostname of node rank 0 (on ens1)
#   NODE_RANK      0 for primary, 1..NUM_NODES-1 for workers
#   NODE_ADDR      Private IP/hostname of this node (on ens1)
#   NUM_NODES      Total number of nodes in the cluster
#
# Optional environment variables:
#   ENIF_INSTANT_CLUSTER_MODE    cluster (default: master + worker routing) | rpc (VRAM merging)
#   ENIF_PORT                    HTTP port for enif serve (default: 1234)
#   ENIF_RPC_PORT                RPC worker port for rpc mode (default: 50052)
#   ENIF_RPC_MEM_MIB             Optional --mem-mib cap per RPC worker
#   ENIF_CLUSTER_API_KEY         Operator API key used for worker self-registration and polling
#   ENIF_CLUSTER_ALLOW_REGISTER  Set true on primary (auto-enabled in cluster mode on rank 0)
set -eu

: "${PRIMARY_ADDR:?PRIMARY_ADDR must be set}"
: "${NODE_RANK:?NODE_RANK must be set}"
: "${NODE_ADDR:?NODE_ADDR must be set}"
: "${NUM_NODES:?NUM_NODES must be set}"

cluster_mode="${ENIF_INSTANT_CLUSTER_MODE:-cluster}"
http_port="${ENIF_PORT:-1234}"
rpc_port="${ENIF_RPC_PORT:-50052}"

case "$cluster_mode" in
    cluster)
        export ENIF_INSTANT_CLUSTER_MODE=cluster
        if [ "$NODE_RANK" = "0" ]; then
            echo "Starting Enif cluster primary (rank 0/${NUM_NODES}) on ${NODE_ADDR}:${http_port} ..."
            export ENIF_CLUSTER_ENABLED="${ENIF_CLUSTER_ENABLED:-true}"
            export ENIF_CLUSTER_ALLOW_REGISTER="${ENIF_CLUSTER_ALLOW_REGISTER:-true}"
        else
            echo "Starting Enif cluster worker (rank ${NODE_RANK}/${NUM_NODES}) on ${NODE_ADDR}:${http_port} -> primary ${PRIMARY_ADDR}:${http_port} ..."
        fi
        # `enif serve` handles primary auto-configuration and worker self-registration with backoff.
        exec enif-entrypoint serve --host 0.0.0.0 --port "$http_port"
        ;;

    rpc)
        if [ "$NODE_RANK" = "0" ]; then
            echo "Starting Enif RPC primary (rank 0/${NUM_NODES}) on ${NODE_ADDR}:${http_port} ..."
            if [ -n "${ENIF_RPC_SERVERS:-}" ]; then
                echo "Configured RPC workers: ${ENIF_RPC_SERVERS}"
            else
                echo "Note: configure RPC worker addresses (ip:${rpc_port},...) in your model preset or config.toml."
            fi
            exec enif-entrypoint serve --host 0.0.0.0 --port "$http_port"
        else
            echo "Starting Enif RPC worker (rank ${NODE_RANK}/${NUM_NODES}) on ${NODE_ADDR}:${rpc_port} (private ens1 only) ..."
            export ENIF_MODE=rpc-worker
            export ENIF_RPC_HOST="${NODE_ADDR}"
            export ENIF_RPC_PORT="${rpc_port}"
            exec enif-entrypoint
        fi
        ;;

    *)
        echo "error: unsupported ENIF_INSTANT_CLUSTER_MODE='$cluster_mode' (expected cluster or rpc)" >&2
        exit 2
        ;;
esac
