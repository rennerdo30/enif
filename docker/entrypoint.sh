#!/bin/sh
# Container entrypoint for Enif server images.
#
# Environment variables:
#   ENIF_MODE           serve (default) | runpod-lb | runpod-serverless | rpc-worker
#   ENIF_HOME           Data directory (default: /var/lib/enif, or /workspace/enif on RunPod pods)
#   ENIF_AUTO_RUNTIME   cuda | vulkan | rocm | cpu | off (installs llama.cpp on first start)
#   ENIF_INTERNAL_PORT  Loopback port for runpod-serverless mode (default: 1234)
#   ENIF_RPC_HOST       Bind address for rpc-worker mode (default: 0.0.0.0)
#   ENIF_RPC_PORT       Bind port for rpc-worker mode (default: 50052)
#   ENIF_RPC_MEM_MIB    Optional VRAM limit passed as --mem-mib to enif rpc-worker
#   PORT / PORT_HEALTH  Ports used by RunPod Load-Balancing Serverless (runpod-lb)
set -eu

# Auto-detect RunPod persistent network volume unless ENIF_HOME was customized.
if [ -n "${RUNPOD_POD_ID:-}" ] && [ -w /workspace ] && [ "${ENIF_HOME:-/var/lib/enif}" = "/var/lib/enif" ]; then
    ENIF_HOME="/workspace/enif"
    mkdir -p "$ENIF_HOME"
fi
ENIF_HOME="${ENIF_HOME:-/var/lib/enif}"
export ENIF_HOME

mode="${ENIF_MODE:-serve}"
backend="${ENIF_AUTO_RUNTIME:-off}"

# Install the llama.cpp runtime into the data volume on first start when needed.
install_runtime_if_needed() {
    if [ "$backend" = "off" ]; then
        return 0
    fi
    if enif runtime status 2>/dev/null | grep -q "No llama-server binary found"; then
        echo "Installing the llama.cpp runtime ($backend) into $ENIF_HOME ..."
        enif runtime install --backend "$backend" \
            || echo "warning: runtime install failed; install it from the web UI (Hardware & Runtime)" >&2
    fi
}

case "$mode" in
    serve)
        if [ "${1:-}" = "serve" ]; then
            install_runtime_if_needed
        fi
        exec enif "$@"
        ;;

    runpod-lb)
        install_runtime_if_needed
        # PORT_HEALTH is read directly by `enif serve`. Default to 8000 for non-root UID 1000.
        exec enif serve --host 0.0.0.0 --port "${PORT:-8000}"
        ;;

    runpod-serverless)
        install_runtime_if_needed
        internal_port="${ENIF_INTERNAL_PORT:-1234}"
        startup_timeout="${ENIF_STARTUP_TIMEOUT_SECS:-900}"
        enif_pid=""
        handler_pid=""

        cleanup() {
            rc=$?
            trap - EXIT INT TERM
            if [ -n "$handler_pid" ] && kill -0 "$handler_pid" 2>/dev/null; then
                kill -TERM "$handler_pid" 2>/dev/null || true
            fi
            if [ -n "$enif_pid" ] && kill -0 "$enif_pid" 2>/dev/null; then
                kill -TERM "$enif_pid" 2>/dev/null || true
            fi
            if [ -n "$handler_pid" ]; then
                wait "$handler_pid" 2>/dev/null || true
            fi
            if [ -n "$enif_pid" ]; then
                wait "$enif_pid" 2>/dev/null || true
            fi
            exit "$rc"
        }

        forward_signal() {
            if [ -n "$handler_pid" ] && kill -0 "$handler_pid" 2>/dev/null; then
                kill -TERM "$handler_pid" 2>/dev/null || true
            fi
            if [ -n "$enif_pid" ] && kill -0 "$enif_pid" 2>/dev/null; then
                kill -TERM "$enif_pid" 2>/dev/null || true
            fi
        }

        trap cleanup EXIT
        trap forward_signal INT TERM

        echo "Starting local enif serve on 127.0.0.1:${internal_port} ..."
        enif serve --host 127.0.0.1 --port "$internal_port" &
        enif_pid=$!

        ping_url="http://127.0.0.1:${internal_port}/ping"
        elapsed=0
        echo "Waiting for ${ping_url} to report HTTP 200 ..."
        while true; do
            if ! kill -0 "$enif_pid" 2>/dev/null; then
                echo "error: enif serve exited before becoming ready" >&2
                wait "$enif_pid" || true
                exit 1
            fi

            status=$(python3 -c '
import sys, urllib.request, urllib.error
try:
    with urllib.request.urlopen(sys.argv[1], timeout=5) as resp:
        print(resp.status)
except urllib.error.HTTPError as e:
    print(e.code)
except Exception:
    print("0")
' "$ping_url")

            case "$status" in
                200)
                    echo "enif serve is ready."
                    break
                    ;;
                503)
                    echo "error: ${ping_url} returned HTTP 503 (startup failed)" >&2
                    exit 1
                    ;;
                *)
                    if [ "$elapsed" -ge "$startup_timeout" ]; then
                        echo "error: timed out after ${startup_timeout}s waiting for ${ping_url} (last status: ${status})" >&2
                        exit 1
                    fi
                    sleep 1
                    elapsed=$((elapsed + 1))
                    ;;
            esac
        done

        python3 /usr/local/bin/enif-runpod-handler.py &
        handler_pid=$!
        while kill -0 "$handler_pid" 2>/dev/null; do
            if ! kill -0 "$enif_pid" 2>/dev/null; then
                echo "error: enif serve exited unexpectedly; stopping serverless handler" >&2
                kill -TERM "$handler_pid" 2>/dev/null || true
                wait "$handler_pid" 2>/dev/null || true
                exit 1
            fi
            sleep 2
        done
        wait "$handler_pid"
        ;;

    rpc-worker)
        install_runtime_if_needed
        set -- rpc-worker --host "${ENIF_RPC_HOST:-0.0.0.0}" --port "${ENIF_RPC_PORT:-50052}"
        if [ -n "${ENIF_RPC_MEM_MIB:-}" ]; then
            set -- "$@" --mem-mib "$ENIF_RPC_MEM_MIB"
        fi
        exec enif "$@"
        ;;

    *)
        echo "error: unsupported ENIF_MODE='$mode' (expected serve, runpod-lb, runpod-serverless, or rpc-worker)" >&2
        exit 2
        ;;
esac
