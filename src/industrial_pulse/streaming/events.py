"""Event contracts for Kafka topics. Inference topics never carry RUL truth or proxy labels."""

from __future__ import annotations

import hashlib
import math
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = "1"
TOPICS = {
    "sensor": "sensor.raw.v1",
    "prediction": "prediction.v1",
    "explain_request": "explain.request.v1",
    "explain_result": "explain.result.v1",
    "alert": "maintenance.alert.v1",
    "dlq": "sensor.dlq.v1",
}


def stable_event_id(replay_id: str, engine_key: str, cycle: int) -> str:
    return hashlib.sha256(f"{replay_id}|{engine_key}|{int(cycle)}".encode()).hexdigest()[:32]


def stable_id(*parts: object) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:32]


class SensorEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1"] = SCHEMA_VERSION
    event_id: str = Field(min_length=8, max_length=64)
    # Namespaces: official train/test keys, or replayed copies under sim / simN (repeatable demos).
    engine_key: str = Field(pattern=r"^FD00[1-4]/(train|test|sim\d{0,4})/\d{3}$")
    subset: Literal["FD001", "FD002", "FD003", "FD004"]
    cycle: int = Field(ge=1)
    event_time: datetime
    ingest_time: datetime | None = None
    settings: list[float] = Field(min_length=3, max_length=3)
    sensors: list[float] = Field(min_length=21, max_length=21)

    @field_validator("settings", "sensors")
    @classmethod
    def finite(cls, v: list[float]) -> list[float]:
        if not all(math.isfinite(x) for x in v):
            raise ValueError("non-finite value")
        return v

    def stamped(self) -> SensorEvent:
        return self.model_copy(update={"ingest_time": self.ingest_time or datetime.now(UTC)})


class PredictionOut(BaseModel):
    prediction_id: str
    event_id: str
    engine_key: str
    cycle: int
    status: Literal["ok", "warmup"]
    rul_pred: float | None
    anomaly_score: float | None
    score_type: str
    anomaly_threshold: float | None
    release_id: str
    rul_model_version: str
    anomaly_model_version: str
    feature_schema_hash: str
    history_len: int
    duplicate: bool = False
