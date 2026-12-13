from industrial_pulse.web import engine_map as em


def _record(sensor: int, value: float) -> dict:
    return {"feature_id": f"sensor_{sensor:02d}__window30", "signed_attribution": value}


def test_station_colour_follows_how_much_its_sensors_lower_the_estimate():
    records = [_record(11, -29.4), _record(3, -1.0), _record(2, -7.0), _record(4, 40.0)]
    by_number = {s["number"]: s for s in em.stations(records, {})}
    assert by_number[4]["level"] == "strong"  # sensors 3 and 11 together
    assert round(by_number[4]["lowering"], 1) == 30.4
    assert by_number[3]["level"] == "some"
    assert by_number[5]["level"] == "little"  # raising the estimate is not a concern
    assert by_number[1]["lines"] == ["Not used by the model"]


def test_nothing_is_coloured_before_an_explanation_exists():
    items = em.stations([], {})
    assert {s["level"] for s in items} == {"none"}
    svg = em.diagram(items)
    assert "pulse" not in svg and "style=" not in svg  # the CSP forbids inline styles


def test_trend_words():
    assert em.trend([1.0, 2.0] * 30) == "steady"
    assert em.trend([1.0, 2.0] * 20 + [9.0] * 10) == "rising"
    assert em.trend([1.0, 2.0] * 20 + [-9.0] * 10) == "falling"
    assert em.trend([1.0] * 5) == ""
