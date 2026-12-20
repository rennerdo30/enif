# Enif server image (headless `enif serve` with the web UI).
#
#   docker build --target cuda -t enif:cuda .     # NVIDIA GPUs (needs the NVIDIA Container Toolkit)
#   docker build --target cpu  -t enif:cpu  .     # CPU only
#
#   docker run -d --gpus all -p 1234:1234 -v enif-data:/var/lib/enif enif:cuda
#
# All state (config, accounts, models, llama.cpp runtime, logs) lives in /var/lib/enif.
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

FROM ubuntu:24.04 AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
ENV PATH="/root/.cargo/bin:${PATH}"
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

FROM debian:trixie-slim AS cpu
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home --home-dir /var/lib/enif --shell /usr/sbin/nologin enif
COPY --from=bin /usr/local/bin/enif /usr/local/bin/enif
COPY docker/entrypoint.sh /usr/local/bin/enif-entrypoint
ENV ENIF_HOME=/var/lib/enif \
    ENIF_AUTO_RUNTIME=cpu
USER enif
WORKDIR /var/lib/enif
VOLUME /var/lib/enif
EXPOSE 1234
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD ["enif", "--server-url", "http://127.0.0.1:1234", "health"]
ENTRYPOINT ["enif-entrypoint"]
CMD ["serve", "--host", "0.0.0.0", "--port", "1234"]
