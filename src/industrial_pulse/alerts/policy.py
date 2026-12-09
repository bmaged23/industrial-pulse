"""Configurable alert policy with persistence, hysteresis and cooldown.

Thresholds are simulation settings, not real aircraft maintenance limits.

Levels: normal < warning < critical. A level is *raised* only after the condition holds for
`persistence` consecutive events. It is *cleared* (stepped down) only after the lower level
holds for `recovery` consecutive events and RUL has moved above the threshold plus a hysteresis
margin. Re-raising the same level within `cooldown_cycles` of its last raise is suppressed
(deduplication).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

LEVELS = {"normal": 0, "warning": 1, "critical": 2}


@dataclass(frozen=True)
class AlertPolicyConfig:
    version: str = "alert-policy-v1"
    warning_rul: float = 50.0
    critical_rul: float = 20.0
    warning_score: float | None = None  # validation-derived anomaly thresholds
    critical_score: float | None = None
    persistence: int = 3
    recovery: int = 3
    rul_hysteresis: float = 5.0
    cooldown_cycles: int = 10

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> AlertPolicyConfig:
        return cls(**(d or {}))


@dataclass
class EngineAlertState:
    level: str = "normal"
    candidate: str = "normal"
    streak: int = 0
    last_raised_cycle: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "candidate": self.candidate,
            "streak": self.streak,
            "last_raised_cycle": dict(self.last_raised_cycle),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> EngineAlertState:
        if not d:
            return cls()
        return cls(d["level"], d["candidate"], d["streak"], dict(d.get("last_raised_cycle", {})))


def _rul_level(rul: float, cfg: AlertPolicyConfig, current: str) -> str:
    # Hysteresis: once at a level, RUL must exceed threshold + margin to step down.
    crit = cfg.critical_rul + (cfg.rul_hysteresis if current == "critical" else 0.0)
    warn = cfg.warning_rul + (cfg.rul_hysteresis if current in ("warning", "critical") else 0.0)
    if rul <= crit:
        return "critical"
    if rul <= warn:
        return "warning"
    return "normal"


def _score_level(score: float | None, cfg: AlertPolicyConfig) -> str:
    if score is None:
        return "normal"
    if cfg.critical_score is not None and score >= cfg.critical_score:
        return "critical"
    if cfg.warning_score is not None and score >= cfg.warning_score:
        return "warning"
    return "normal"


def evaluate(
    state: EngineAlertState,
    cycle: int,
    rul: float | None,
    score: float | None,
    cfg: AlertPolicyConfig,
) -> tuple[EngineAlertState, dict[str, Any] | None]:
    """Advance the state with one prediction. Returns (new_state, alert_event_or_None)."""
    if rul is None:  # warm-up or missing prediction: hold state
        return state, None
    by_rul = _rul_level(rul, cfg, state.level)
    by_score = _score_level(score, cfg)
    target = max(by_rul, by_score, key=LEVELS.__getitem__)
    conflict = by_rul != by_score and score is not None and cfg.warning_score is not None

    new = EngineAlertState(
        state.level, state.candidate, state.streak, dict(state.last_raised_cycle)
    )
    if target == new.candidate:
        new.streak += 1
    else:
        new.candidate, new.streak = target, 1

    event = None
    going_up = LEVELS[target] > LEVELS[new.level]
    going_down = LEVELS[target] < LEVELS[new.level]
    if going_up and new.streak >= cfg.persistence:
        last = new.last_raised_cycle.get(target)
        suppressed = last is not None and cycle - last < cfg.cooldown_cycles
        new.level = target
        if not suppressed:
            new.last_raised_cycle[target] = cycle
            event = {
                "kind": "raised",
                "severity": target,
                "cycle": cycle,
                "reason": {
                    "rul": rul,
                    "rul_level": by_rul,
                    "score": score,
                    "score_level": by_score,
                    "rul_score_conflict": conflict,
                    "persistence": cfg.persistence,
                },
                "policy_version": cfg.version,
            }
    elif going_down and new.streak >= cfg.recovery:
        prev = new.level
        new.level = target
        event = {
            "kind": "cleared",
            "severity": target,
            "previous": prev,
            "cycle": cycle,
            "reason": {"rul": rul, "score": score, "recovery": cfg.recovery},
            "policy_version": cfg.version,
        }
    return new, event
