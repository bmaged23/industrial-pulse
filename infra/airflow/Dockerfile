# Airflow image for IndustrialPulse. Build context = repository root:
#   docker build -f infra/airflow/Dockerfile .
# Airflow 3.0.6 pins SQLAlchemy 1.4 / pandas 2.1 / pyarrow 18, while the application needs
# SQLAlchemy 2 / pandas >= 2.2 / pyarrow 23. So the application gets its OWN virtualenv
# (/opt/ip-venv) and the engineer DAG tasks run there via @task.external_python; Airflow's own
# interpreter only gets the package without dependencies, for the small DAG helper module.
FROM apache/airflow:3.0.6-python3.12
COPY --chown=airflow:root pyproject.toml uv.lock README.md /opt/ip/
COPY --chown=airflow:root src /opt/ip/src
COPY --chown=airflow:root configs /app/configs
COPY --chown=airflow:root airflow/dags /opt/airflow/dags
# The image's default user cannot write to /opt: create the venv directory as root.
USER root
RUN mkdir -p /opt/ip-venv && chown airflow:root /opt/ip-venv && chmod 775 /opt/ip-venv
USER airflow
# CPU-only PyTorch first (the PyPI default wheel pulls ~2 GB of CUDA libraries).
RUN python -m venv /opt/ip-venv \
 && /opt/ip-venv/bin/pip install --no-cache-dir "torch>=2.4,<2.9" \
      --index-url https://download.pytorch.org/whl/cpu \
 && /opt/ip-venv/bin/pip install --no-cache-dir "/opt/ip[serve,mlops,xai,torch]" \
 && pip install --no-cache-dir --no-deps /opt/ip
ENV IP_PYTHON=/opt/ip-venv/bin/python
