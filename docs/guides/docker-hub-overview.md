# IndustrialPulse

> Draft of the Docker Hub overview page for `bmaged23/industrial-pulse`. The image is not published yet.

**Predictive maintenance for turbofan engines:** remaining-life prediction, early warning and explanations,
served by a REST API, Kafka workers and a web console for the engineer.

Source, documentation and results: https://github.com/bmaged23/industrial-pulse

## What is in the image

One image, several roles, chosen by the command: API and console, stream worker, outbox publisher,
explanation worker, dashboard and setup jobs. Python 3.12, CPU PyTorch, runs as a non-root user.

## Run it

The image needs PostgreSQL, Kafka and Redis, so start it with the project's Compose file:

```bash
git clone https://github.com/bmaged23/industrial-pulse.git
cd industrial-pulse
cp .env.example .env     # replace every password
docker compose up -d
```

Console: http://127.0.0.1:8000/ui/ . API documentation: http://127.0.0.1:8000/docs .

## Tags

`latest` and version numbers such as `1.0.0`.

## Configuration

Set through environment variables; see the settings guide in the repository.

## Notes

A research prototype on NASA's simulated C-MAPSS data. Not for real maintenance or safety decisions. MIT licence.
