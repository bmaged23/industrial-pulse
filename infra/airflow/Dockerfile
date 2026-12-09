# Airflow image with the IndustrialPulse package installed (the DAGs import it inside tasks).
# Build context = repository root:  docker build -f infra/airflow/Dockerfile .
# NOT yet built or run in this repository's CI: the DAGs themselves are verified against
# apache-airflow 3.0.6 by tests/unit/test_airflow_dags.py (DagBag), not this image.
FROM apache/airflow:3.0.6-python3.12
COPY --chown=airflow:root pyproject.toml uv.lock README.md /opt/ip/
COPY --chown=airflow:root src /opt/ip/src
COPY --chown=airflow:root configs /app/configs
COPY --chown=airflow:root airflow/dags /opt/airflow/dags
RUN pip install --no-cache-dir "/opt/ip[mlops,xai]"
