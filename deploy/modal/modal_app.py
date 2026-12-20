# MIT License - Enif scale-to-zero deployment on Modal.
#
# Deploy:
#   modal deploy deploy/modal/modal_app.py
#
# Environment variables (set via Modal Secrets or local env before deploy):
#   ENIF_MODAL_GPU                 GPU spec (default: "L40S")
#   ENIF_MODAL_SCALEDOWN_WINDOW    Idle seconds before scale-to-zero (default: 300)
#   ENIF_BOOTSTRAP_ADMIN_USER      Optional initial admin username
#   ENIF_BOOTSTRAP_ADMIN_PASSWORD  Optional initial admin password
#   ENIF_BOOTSTRAP_API_KEY         Optional API key protecting /v1
#   ENIF_BOOTSTRAP_MODELS          Optional comma-separated models to download
#   ENIF_PRELOAD_MODEL             Optional model to preload before serving
#   HF_TOKEN                       Optional Hugging Face token for gated models

from __future__ import annotations

import os
import subprocess

import modal

APP_NAME = "enif"
PORT = 1234
GPU_SPEC = os.environ.get("ENIF_MODAL_GPU", "L40S")
SCALEDOWN_WINDOW = int(os.environ.get("ENIF_MODAL_SCALEDOWN_WINDOW", "300"))
VOLUME_NAME = "enif-data"
DATA_DIR = "/var/lib/enif"

image = modal.Image.from_registry(
    "ghcr.io/rennerdo30/enif:cuda",
    add_python="3.12",
).env(
    {
        "ENIF_MODE": "serve",
        "ENIF_HOME": DATA_DIR,
        "ENIF_AUTO_RUNTIME": "cuda",
    }
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu=GPU_SPEC,
    volumes={DATA_DIR: volume},
    scaledown_window=SCALEDOWN_WINDOW,
    timeout=3600,
    secrets=[modal.Secret.from_name("enif-env", required=False)],
)
@modal.web_server(PORT, startup_timeout=600)
def serve() -> None:
    subprocess.Popen(
        ["enif-entrypoint", "serve", "--host", "0.0.0.0", "--port", str(PORT)],
        env=os.environ.copy(),
    )
