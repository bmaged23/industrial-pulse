# API guide

[Back to the main README](../../README.md)

Base URL on your machine: `http://127.0.0.1:8000`. Interactive documentation: `/docs`.

## Signing in

| Who | How |
|---|---|
| A program or sensor gateway | header `X-API-Key: <API_KEY from .env>` |
| An engineer | `POST /v1/auth/login`, then header `Authorization: Bearer <token>`; access is limited to that engineer's engines |

If `API_KEY` is empty, requests without credentials are treated as a local program. Set it before exposing the API.

## Endpoints

| Method and path | What it does |
|---|---|
| `POST /v1/predict` | take one sensor reading, store it, return remaining life and warning score |
| `GET /v1/engines` | list engines |
| `GET /v1/engines/{engine}/history` | readings and predictions of one engine |
| `GET /v1/predictions/{id}/explanation` | which sensors drove one prediction |
| `GET /v1/alerts` | list alerts |
| `POST /v1/alerts/{id}/ack` | acknowledge an alert |
| `POST /v1/replays` | replay recorded engines into Kafka |
| `GET /v1/replays` | replay status |
| `GET /v1/model` | the model release in use |
| `POST /v1/retraining` | request retraining |
| `GET /v1/retraining` | follow requests and their release checks |
| `POST /v1/retraining/{id}/decision` | approve or reject a candidate |
| `POST /v1/auth/login`, `POST /v1/auth/logout` | sign in and out |
| `GET /v1/me`, `GET /v1/audit` | your account and your actions |
| `GET /healthz`, `GET /readyz` | alive, and ready to serve |
| `GET /metrics` | Prometheus metrics (token required if `METRICS_TOKEN` is set) |

## Example: predict

One event per engine per cycle. `event_id` makes a resend harmless: the same id is stored once.
The model needs 31 cycles of history; before that the answer has status `warmup`.

`POST /v1/predict`

```json
{
  "schema_version": "1",
  "event_id": "591091a2aa60f3a52c8e407937bb4491",
  "engine_key": "FD001/sim4870/001",
  "subset": "FD001",
  "cycle": 100,
  "event_time": "2026-12-12T13:41:17.255749+00:00",
  "settings": [-0.0021, -0.0003, 100.0],
  "sensors": [518.67, 642.22, 1589.63, 1411.35, 14.62, 21.61, 554.22, 2388.07, 9045.72, 1.3, 47.64, 521.55, 2388.08, 8132.49, 8.4241, 0.03, 392.0, 2388.0, 100.0, 38.93, 23.409]
}
```

Answer (some fields left out):

```json
{
  "engine_key": "FD001/sim4870/001",
  "cycle": 100,
  "status": "ok",
  "rul_pred": 113.41,
  "anomaly_score": 1.1240092711447976e-07,
  "anomaly_threshold": 0.8896034952590721,
  "release_id": "release-20261210T152841Z-1be66e",
  "history_len": 100,
  "duplicate": false
}
```

`rul_pred` is the remaining life in cycles. `anomaly_score` is a classifier score, not a calibrated probability.
