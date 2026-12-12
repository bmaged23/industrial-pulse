# Monitoring guide

[Back to the main README](../../README.md)

```bash
docker compose --profile monitoring up -d
```

Open `http://127.0.0.1:3000` and sign in as `admin` with `GRAFANA_ADMIN_PASSWORD`.

![Grafana dashboard](../images/monitoring/grafana_dashboard.png)

| Chart | What it tells you |
|---|---|
| API request rate | requests per second by route |
| API latency p50 / p95 / p99 | how long the API takes to answer |
| Event-to-durable latency | time from sending an event to storing its result (Kafka path) |
| Worker events by outcome | stored, duplicate, late or invalid events |
| Predictions by status and path | predictions per second, Kafka and HTTP |
| HTTP 5xx ratio | share of requests that fail |

Prometheus reads the API (both processes) and every Kafka worker. Alert rules are in
[`infra/prometheus/rules.yml`](../../infra/prometheus/rules.yml); they are evaluated, but not sent to a pager or chat.
The screenshot was taken at 10 events per second on each path; it is not a load test.
