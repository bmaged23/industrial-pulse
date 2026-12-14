# syntax=docker/dockerfile:1.7
# Multi-stage build. Base images are pinned by digest.
#   runtime: API, Kafka worker, outbox, explain worker, replay, dashboard, bootstrap. Includes CPU
#            PyTorch + captum: the served RUL model is the Task 1 Transformer. No dev tools.
#   train:   runtime + the full XAI extras (LIME) for one-shot research jobs
ARG PYTHON_IMAGE=python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app
# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project \
      --extra serve --extra explain --extra dashboard --extra torch
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable \
      --extra serve --extra explain --extra dashboard --extra torch

FROM builder AS builder-train
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable \
      --extra serve --extra explain --extra dashboard --extra torch --extra xai

FROM ${PYTHON_IMAGE} AS runtime
LABEL org.opencontainers.image.title="industrial-pulse" \
      org.opencontainers.image.description="Predictive maintenance research prototype on NASA C-MAPSS (simulated data; not for aviation use)" \
      org.opencontainers.image.source="https://github.com/bmaged23/industrial-pulse" \
      org.opencontainers.image.licenses="MIT"
# Debian security fixes released after the pinned base image: the release scan blocks on any
# fixable high or critical finding. libgomp1 is the OpenMP runtime LightGBM needs: its wheels leave
# it to the system, and PyTorch's own copy only covered for it when PyTorch happened to load first.
RUN export DEBIAN_FRONTEND=noninteractive \
 && apt-get update && apt-get upgrade -y \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --create-home --shell /usr/sbin/nologin app
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    INDUSTRIAL_PULSE_ROOT=/app INDUSTRIAL_PULSE_DATA=/data RELEASES_DIR=/artifacts/releases
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY configs ./configs
COPY migrations ./migrations
COPY alembic.ini pyproject.toml uv.lock ./
COPY dashboard ./dashboard
RUN mkdir -p /data /artifacts && chown -R app:app /data /artifacts
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).status==200 else 1)" || exit 1
CMD ["uvicorn", "industrial_pulse.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime AS train
USER root
COPY --from=builder-train /opt/venv /opt/venv
USER app
HEALTHCHECK NONE
ENTRYPOINT ["industrial-pulse"]
CMD ["--help"]
