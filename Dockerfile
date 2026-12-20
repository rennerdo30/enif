# Enif server image (headless `enif serve` with the web UI).
#
#   docker build --target cuda              -t enif:cuda .              # NVIDIA GPUs (needs the NVIDIA Container Toolkit)
#   docker build --target rocm              -t enif:rocm .              # AMD GPUs via ROCm
#   docker build --target cpu               -t enif:cpu  .              # CPU only
#   docker build --target runpod-serverless -t enif:runpod-serverless . # RunPod Queue-Based Serverless
#
#   docker run -d --gpus all -p 1234:1234 -v enif-data:/var/lib/enif enif:cuda
#
# All state (config, accounts, models, llama.cpp runtime, logs) lives in /var/lib/enif
# (or /workspace/enif automatically on RunPod pods when /workspace is writable).
# On first start the matching llama.cpp runtime is downloaded unless ENIF_AUTO_RUNTIME=off.
#
# By default the binary is compiled here. Release builds pass --build-arg ENIF_BIN=prebuilt and put
# the natively built server binaries in docker/bin/<amd64|arm64>/enif, which avoids compiling
# under emulation for other architectures.
ARG ENIF_BIN=build

FROM node:26-bookworm-slim AS web
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM rust:1.99.1-bookworm AS build
WORKDIR /src
COPY . .
COPY --from=web /src/web/dist web/dist
RUN cargo build --release --locked -p enif-cli \
    && install -m 755 target/release/enif /usr/local/bin/enif

FROM debian:bookworm-slim AS prebuilt
ARG TARGETARCH
COPY docker/bin/${TARGETARCH}/enif /usr/local/bin/enif
RUN chmod 755 /usr/local/bin/enif

FROM ${ENIF_BIN} AS bin

FROM nvidia/cuda:12.9.2-runtime-ubuntu24.04 AS cuda
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libstdc++6 libvulkan1 \
    && rm -rf /var/lib/apt/lists/* \
    && (userdel -r ubuntu 2>/dev/null || true) \
    && useradd --uid 1000 --create-home --home-dir /var/lib/enif --shell /usr/sbin/nologin enif
COPY --from=bin /usr/local/bin/enif /usr/local/bin/enif
COPY docker/entrypoint.sh /usr/local/bin/enif-entrypoint
RUN chmod +x /usr/local/bin/enif-entrypoint
ENV ENIF_HOME=/var/lib/enif \
    ENIF_AUTO_RUNTIME=cuda \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
USER enif
WORKDIR /var/lib/enif
VOLUME /var/lib/enif
EXPOSE 1234
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD ["enif", "--server-url", "http://127.0.0.1:1234", "health"]
ENTRYPOINT ["enif-entrypoint"]
CMD ["serve", "--host", "0.0.0.0", "--port", "1234"]

FROM ubuntu:24.04 AS rocm
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libstdc++6 libvulkan1 \
    && rm -rf /var/lib/apt/lists/* \
    && (userdel -r ubuntu 2>/dev/null || true) \
    && useradd --uid 1000 --create-home --home-dir /var/lib/enif --shell /usr/sbin/nologin enif
COPY --from=bin /usr/local/bin/enif /usr/local/bin/enif
COPY docker/entrypoint.sh /usr/local/bin/enif-entrypoint
RUN chmod +x /usr/local/bin/enif-entrypoint
ENV ENIF_HOME=/var/lib/enif \
    ENIF_AUTO_RUNTIME=rocm
# Note: Pass `--device=/dev/kfd --device=/dev/dri --group-add video --group-add render` when running ROCm containers.
USER enif
WORKDIR /var/lib/enif
VOLUME /var/lib/enif
EXPOSE 1234
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD ["enif", "--server-url", "http://127.0.0.1:1234", "health"]
ENTRYPOINT ["enif-entrypoint"]
CMD ["serve", "--host", "0.0.0.0", "--port", "1234"]

FROM debian:trixie-slim AS cpu
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home --home-dir /var/lib/enif --shell /usr/sbin/nologin enif
COPY --from=bin /usr/local/bin/enif /usr/local/bin/enif
COPY docker/entrypoint.sh /usr/local/bin/enif-entrypoint
RUN chmod +x /usr/local/bin/enif-entrypoint
ENV ENIF_HOME=/var/lib/enif \
    ENIF_AUTO_RUNTIME=cpu
USER enif
WORKDIR /var/lib/enif
VOLUME /var/lib/enif
EXPOSE 1234
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD ["enif", "--server-url", "http://127.0.0.1:1234", "health"]
ENTRYPOINT ["enif-entrypoint"]
CMD ["serve", "--host", "0.0.0.0", "--port", "1234"]

# RunPod Queue-Based Serverless worker.
# Note: Some cloud platforms mount /workspace owned by root; override container user or set
# ENIF_HOME to a writable path if your volume does not grant UID 1000 write access.
FROM cuda AS runpod-serverless
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --break-system-packages "runpod>=2.5,<3" "httpx>=0.28,<1"
COPY docker/runpod_handler.py /usr/local/bin/enif-runpod-handler.py
RUN chmod +x /usr/local/bin/enif-runpod-handler.py
ENV ENIF_MODE=runpod-serverless \
    ENIF_INTERNAL_PORT=1234
USER enif
