# IndustrialPulse Airflow

**The retraining pipelines of IndustrialPulse**, predictive maintenance for turbofan engines.

Apache Airflow 3.0.6 with the project's DAGs: train a candidate model, run the release checks, wait for an engineer's approval, then switch the live model or keep the old one.

Main image: `bmaged23/industrial-pulse`.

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
