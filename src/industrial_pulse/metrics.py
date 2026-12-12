"""Prometheus metrics shared by the two serving paths.

The API (path="sync") and the Kafka worker (path="kafka") count predictions in the same metric, so
it is defined once here: defining it in both modules would clash when one process imports both.
"""

try:
    from prometheus_client import Counter

    PREDICTIONS = Counter("ip_predictions_total", "Predictions by status", ["status", "path"])
except ImportError:  # pragma: no cover
    PREDICTIONS = None
