#!/bin/sh
# Container entrypoint: installs the llama.cpp runtime on first start (into the data volume),
# then runs enif. Set ENIF_AUTO_RUNTIME=off to skip, or to cuda|vulkan|rocm|cpu to choose.
set -eu

backend="${ENIF_AUTO_RUNTIME:-off}"
if [ "$backend" != "off" ] && [ "${1:-}" = "serve" ]; then
    if enif runtime status 2>/dev/null | grep -q "No llama-server binary found"; then
        echo "Installing the llama.cpp runtime ($backend) into $ENIF_HOME ..."
        enif runtime install --backend "$backend" || echo "warning: runtime install failed; install it from the web UI (Hardware & Runtime)" >&2
    fi
fi

exec enif "$@"
