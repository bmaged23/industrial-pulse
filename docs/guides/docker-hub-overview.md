# IndustrialPulse

**Predictive maintenance for turbofan engines:** remaining-life prediction, early warning and explanations.

This image runs the REST API and engineer console, the Kafka stream worker, the outbox publisher, the explanation worker, the dashboard and the setup jobs (the command chooses). Python 3.12, CPU PyTorch, non-root user.

Companion image: `bmaged23/industrial-pulse-airflow` (retraining pipelines).

Source code, documentation, demo video and results: https://github.com/bmaged23/industrial-pulse

## Run the whole system

The images need PostgreSQL, Kafka and Redis, so start them with the project's Compose file:

```bash
git clone https://github.com/bmaged23/industrial-pulse.git
cd industrial-pulse
docker pull bmaged23/industrial-pulse:0.1.0
docker pull bmaged23/industrial-pulse-airflow:0.1.0
docker tag bmaged23/industrial-pulse:0.1.0 industrial-pulse:local
docker tag bmaged23/industrial-pulse-airflow:0.1.0 industrial-pulse-airflow:local
cp .env.example .env     # replace every password
docker compose up -d
```

- Engineer console: http://127.0.0.1:8000/ui/
- API documentation: http://127.0.0.1:8000/docs

The first start downloads the NASA data and trains the model, which takes a few minutes.

## Tags

`0.1.0`, `latest`

## Notes

A research prototype on NASA's simulated C-MAPSS data. Not for real maintenance or safety decisions. MIT licence.
