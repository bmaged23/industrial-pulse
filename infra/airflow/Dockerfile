# syntax=docker/dockerfile:1.7
# Airflow image for IndustrialPulse. Build context = repository root:
#   docker build -f infra/airflow/Dockerfile .
# Airflow 3.0.6 pins SQLAlchemy 1.4 / pandas 2.1 / pyarrow 18, while the application needs
# SQLAlchemy 2 / pandas >= 2.2 / pyarrow 23. So the application gets its OWN virtualenv
# (/opt/ip-venv) and every DAG task that runs project code runs there via @task.external_python;
# Airflow's own interpreter only gets the package without dependencies, for the small DAG helper
# module (tests/unit/test_airflow_dags.py checks that the DAG files keep it that way).
# The application virtualenv is installed from uv.lock, exactly like the app image: a model trained
# here is loaded by the app, so both must use the same library versions (checked at release by
# scripts/ci/check_image_libs.py). CPU-only PyTorch comes from the index set in pyproject.toml.
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d

FROM ${UV_IMAGE} AS uv

FROM apache/airflow:3.0.6-python3.12
COPY --chown=airflow:root pyproject.toml uv.lock README.md /opt/ip/
COPY --chown=airflow:root src /opt/ip/src
COPY --chown=airflow:root configs /app/configs
COPY --chown=airflow:root airflow/dags /opt/airflow/dags
USER root
# System security updates: the release scan blocks on any fixable high or critical finding.
# Debian's certificate list is updated first: the base image's list is too old for some of the
# third-party download mirrors (MariaDB's mirrors redirect to hosts with newer certificate issuers).
# Microsoft's ODBC driver is held, because upgrading it means accepting Microsoft's licence again.
# libgomp1 is the OpenMP runtime LightGBM needs: its wheels leave it to the system, and PyTorch's own
# copy only covered for it when PyTorch happened to load first (the scheduled DAGs load LightGBM first).
# The image's default user cannot write to /opt, so the venv directory is created here as root.
RUN export DEBIAN_FRONTEND=noninteractive \
 && if dpkg -s msodbcsql18 >/dev/null 2>&1; then apt-mark hold msodbcsql18; fi \
 && apt-get update \
 && apt-get install -y --only-upgrade ca-certificates \
 && apt-get -o Acquire::Retries=5 upgrade -y \
 && apt-get -o Acquire::Retries=5 install -y --no-install-recommends libgomp1 \
 && apt-get clean && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /opt/ip-venv && chown airflow:root /opt/ip-venv && chmod 775 /opt/ip-venv
USER airflow
WORKDIR /opt/ip
# uv is mounted only for this step, so it is not part of the image.
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    python -m venv /opt/ip-venv \
 && UV_PROJECT_ENVIRONMENT=/opt/ip-venv UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 uv sync --locked --no-dev --no-editable --no-cache \
      --extra serve --extra mlops --extra xai --extra torch \
 && pip install --no-cache-dir --no-deps /opt/ip
WORKDIR /opt/airflow
ENV IP_PYTHON=/opt/ip-venv/bin/python
