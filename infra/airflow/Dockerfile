# syntax=docker/dockerfile:1.7
# Airflow image for IndustrialPulse. Build context = repository root:
#   docker build -f infra/airflow/Dockerfile .
# Airflow 3.0.6 pins SQLAlchemy 1.4 / pandas 2.1 / pyarrow 18, while the application needs
# SQLAlchemy 2 / pandas >= 2.2 / pyarrow 23. So the application gets its OWN virtualenv
# (/opt/ip-venv) and the engineer DAG tasks run there via @task.external_python; Airflow's own
# interpreter only gets the package without dependencies, for the small DAG helper module.
# The application virtualenv is installed from uv.lock, exactly like the app image: a model trained
# here is loaded by the app, so both must use the same library versions (checked at release by
# scripts/ci/check_image_libs.py). CPU-only PyTorch comes from the index set in pyproject.toml.
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d

FROM ${UV_IMAGE} AS uv

FROM apache/airflow:3.0.6-python3.12
COPY --from=uv /uv /usr/local/bin/uv
COPY --chown=airflow:root pyproject.toml uv.lock README.md /opt/ip/
COPY --chown=airflow:root src /opt/ip/src
COPY --chown=airflow:root configs /app/configs
COPY --chown=airflow:root airflow/dags /opt/airflow/dags
# The image's default user cannot write to /opt: create the venv directory as root.
USER root
RUN mkdir -p /opt/ip-venv && chown airflow:root /opt/ip-venv && chmod 775 /opt/ip-venv
USER airflow
WORKDIR /opt/ip
RUN python -m venv /opt/ip-venv \
 && UV_PROJECT_ENVIRONMENT=/opt/ip-venv UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 uv sync --locked --no-dev --no-editable --no-cache \
      --extra serve --extra mlops --extra xai --extra torch \
 && pip install --no-cache-dir --no-deps /opt/ip
WORKDIR /opt/airflow
ENV IP_PYTHON=/opt/ip-venv/bin/python
