from industrial_pulse.alerts.policy import AlertPolicyConfig, EngineAlertState, evaluate

CFG = AlertPolicyConfig(
    warning_rul=50, critical_rul=20, persistence=3, recovery=3, cooldown_cycles=10
)


def run(seq, cfg=CFG, scores=None):
    state, events = EngineAlertState(), []
    for i, rul in enumerate(seq):
        score = scores[i] if scores else None
        state, ev = evaluate(state, i + 1, rul, score, cfg)
        if ev:
            events.append(ev)
    return state, events


def test_requires_persistence_before_raising():
    _, events = run([100, 45, 45, 100])
    assert events == []
    state, events = run([100, 45, 45, 45])
    assert [e["severity"] for e in events] == ["warning"] and state.level == "warning"
    assert events[0]["cycle"] == 4 and events[0]["policy_version"] == CFG.version


def test_escalates_to_critical():
    _, events = run([45, 45, 45, 15, 15, 15])
    assert [(e["kind"], e["severity"]) for e in events] == [
        ("raised", "warning"),
        ("raised", "critical"),
    ]


def test_hysteresis_blocks_flapping():
    # RUL hovering just above the warning threshold (within the 5-cycle margin) does not clear.
    state, events = run([45, 45, 45, 52, 52, 52, 54, 54])
    assert state.level == "warning" and len(events) == 1


def test_recovery_clears_after_margin_and_streak():
    state, events = run([45, 45, 45, 60, 60, 60])
    assert events[-1]["kind"] == "cleared" and state.level == "normal"


def test_cooldown_deduplicates_reraise():
    seq = [45, 45, 45, 60, 60, 60, 45, 45, 45]
    _, events = run(seq)
    raised = [e for e in events if e["kind"] == "raised"]
    assert len(raised) == 1  # second raise at cycle 9 is within 10 cycles of cycle 3


def test_score_threshold_and_conflict_flag():
    cfg = AlertPolicyConfig(warning_score=0.5, critical_score=0.9, persistence=2)
    _, events = run([120, 120], cfg=cfg, scores=[0.95, 0.95])
    assert events[0]["severity"] == "critical"
    assert events[0]["reason"]["rul_score_conflict"] is True


def test_warmup_none_holds_state():
    state, ev = evaluate(EngineAlertState(), 1, None, None, CFG)
    assert ev is None and state.level == "normal"


def test_state_roundtrip():
    state, _ = run([45, 45, 45])
    assert EngineAlertState.from_dict(state.to_dict()) == state
