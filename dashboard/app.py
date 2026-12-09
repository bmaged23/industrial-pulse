"""IndustrialPulse dashboard (Streamlit). Talks to the API only; never shows ground truth.

Simulated C-MAPSS engines. RUL is in operating cycles. Alert thresholds are simulation
settings, not aircraft maintenance limits.
"""

from __future__ import annotations

import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
API_KEY = os.environ.get("API_KEY", "")
# Validated chart palette (see src/industrial_pulse/evaluation/plotting.py): categorical slots are
# assigned by entity and never cycled; signed attributions use the blue/red diverging pair;
# status colours are reserved for state and ALWAYS appear with an icon and a text label.
SERIES = {"rul": "#257de0", "anomaly": "#f47230"}
POS, NEG = "#257de0", "#ec4647"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS = {
    "normal": ("#0aac23", "✔", "Normal"),
    "warning": ("#fbb315", "▲", "Warning"),
    "critical": ("#dc3c3d", "✖", "Critical"),
}


def badge(level: str) -> str:
    color, icon, label = STATUS.get(level, ("#666666", "•", level))
    return f"{icon} {label}"


def tile(level: str, count: int) -> str:
    color, icon, label = STATUS[level]
    return (
        f"<div style='border-left:6px solid {color};padding:6px 12px;background:#fafafa'>"
        f"<div style='color:{INK_2};font-size:13px'>{icon} {label}</div>"
        f"<div style='color:{INK};font-size:28px;font-weight:600'>{count}</div></div>"
    )


def style(fig: go.Figure, title: str, xaxis: str, yaxis: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=15, color=INK)),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color=INK_2),
        showlegend=len(fig.data) > 1,
        legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(title=xaxis, gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(title=yaxis, gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


st.set_page_config(page_title="IndustrialPulse", layout="wide")


def api(method: str, path: str, **kw):
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    try:
        r = httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=10, **kw)
    except httpx.HTTPError as exc:
        st.error(f"API unreachable: {exc}")
        st.stop()
    if r.status_code >= 400 and r.status_code != 404:
        st.error(f"API error {r.status_code}: {r.text[:300]}")
        st.stop()
    return r


st.title("IndustrialPulse — fleet monitor")
st.caption(
    "Research prototype on simulated NASA C-MAPSS engines. RUL = remaining operating cycles. "
    "Not a certified maintenance tool."
)

# ------------------------------------------------------------------ sidebar: status + replay
with st.sidebar:
    ready = api("GET", "/readyz").json()
    st.subheader("Service")
    st.write(f"Release: `{ready.get('release_id')}`")
    st.write({k: v for k, v in ready.get("checks", {}).items()})
    st.subheader("Replay controls")
    with st.form("replay"):
        subset = st.selectbox("Subset", ["FD001", "FD002", "FD003", "FD004"])
        partition = st.selectbox("Partition", ["test", "train"])
        engines = st.number_input("Engines", 1, 1000, 10)
        rate = st.number_input("Events / second (0 = unthrottled)", 0.0, 100000.0, 50.0)
        ns = st.text_input("Namespace (blank = original keys, e.g. sim1 for a fresh copy)", "")
        if st.form_submit_button("Start replay"):
            body = {
                "subset": subset,
                "partition": partition,
                "engines": int(engines),
                "rate": rate or None,
                "namespace": ns or None,
            }
            st.success(api("POST", "/v1/replays", json=body).json())
    st.button("Refresh")

# ------------------------------------------------------------------ fleet overview
fleet = api("GET", "/v1/engines", params={"limit": 500}).json()
items = pd.DataFrame(fleet["items"])
if items.empty:
    st.info("No engines yet. Start a replay from the sidebar.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Engines", len(items))
for col, lvl in zip((c2, c3), ("normal", "warning"), strict=True):
    col.markdown(tile(lvl, int((items["level"] == lvl).sum())), unsafe_allow_html=True)
c4.markdown(tile("critical", int((items["level"] == "critical").sum())), unsafe_allow_html=True)
st.caption(f"Warm-up (no prediction yet): {int((items['status'] == 'warmup').sum())} engines")

st.subheader("Fleet")
show = items[
    ["engine_key", "level", "status", "last_cycle", "rul_pred", "anomaly_score", "release_id"]
]
show = show.assign(level=show["level"].map(badge))
st.dataframe(show.round(3), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ engine detail
key = st.selectbox("Engine", items["engine_key"].tolist())
hist = api("GET", f"/v1/engines/{key}/history", params={"max_points": 2000}).json()
preds = pd.DataFrame(hist["predictions"])
alerts = pd.DataFrame(
    api("GET", "/v1/alerts", params={"engine_key": key, "limit": 200}).json()["items"]
)

left, right = st.columns(2)
ok = preds[preds["status"] == "ok"]
with left:
    fig = go.Figure()
    fig.add_scatter(
        x=ok["cycle"],
        y=ok["rul_pred"],
        mode="lines",
        name="predicted RUL",
        line=dict(color=SERIES["rul"], width=2),
    )
    if not alerts.empty:  # alert markers carry status colour + distinct symbol + legend label
        for sev, symbol in (("warning", "triangle-up"), ("critical", "x")):
            hit = alerts[(alerts["severity"] == sev) & (alerts["kind"] != "recovery")]
            if hit.empty:
                continue
            at = ok.set_index("cycle").reindex(hit["cycle"])["rul_pred"]
            fig.add_scatter(
                x=hit["cycle"],
                y=at.to_numpy(),
                mode="markers",
                name=f"{badge(sev)} alert",
                marker=dict(
                    color=STATUS[sev][0],
                    symbol=symbol,
                    size=10,
                    line=dict(color="#ffffff", width=1),
                ),
            )
    for lvl, y in (("warning", 50), ("critical", 20)):
        fig.add_hline(
            y=y,
            line_dash="dash",
            line_color=INK_2,
            line_width=1,
            annotation_text=f"{lvl} policy ≤ {y}",
            annotation_font_color=INK_2,
        )
    st.plotly_chart(
        style(fig, "Predicted RUL (cycles)", "cycle", "cycles"), use_container_width=True
    )
    with st.expander("Table view"):
        st.dataframe(ok[["cycle", "rul_pred"]].round(2), hide_index=True)
with right:
    fig = go.Figure()
    fig.add_scatter(
        x=ok["cycle"],
        y=ok["anomaly_score"],
        mode="lines",
        name="near-failure score",
        line=dict(color=SERIES["anomaly"], width=2),
    )
    thr = hist.get("anomaly_threshold")
    if thr is not None:
        fig.add_hline(
            y=thr,
            line_dash="dash",
            line_color=INK_2,
            line_width=1,
            annotation_text="warning threshold",
            annotation_font_color=INK_2,
        )
    st.plotly_chart(
        style(
            fig, "Near-failure classifier score (uncalibrated, not a probability)", "cycle", "score"
        ),
        use_container_width=True,
    )
    with st.expander("Table view"):
        st.dataframe(ok[["cycle", "anomaly_score"]].round(4), hide_index=True)

warm = preds[preds["status"] == "warmup"]
if not warm.empty:
    st.caption(f"Warm-up cycles without predictions: {warm['cycle'].min()}–{warm['cycle'].max()}")

st.subheader("Alert timeline")
if alerts.empty:
    st.write("No alerts for this engine.")
else:
    a = alerts.sort_values("cycle")
    a = a.assign(severity=a["severity"].map(badge))
    st.dataframe(
        a[["cycle", "kind", "severity", "policy_version", "reason"]],
        use_container_width=True,
        hide_index=True,
    )

st.subheader("Why this prediction? (TreeSHAP, signed contribution in cycles)")
latest = ok.iloc[-1] if not ok.empty else None
if latest is None:
    st.write("No completed prediction yet.")
else:
    r = api("GET", f"/v1/predictions/{latest['prediction_id']}/explanation")
    body = r.json()
    if body.get("status") != "done":
        st.info(f"Explanation status: {body.get('status')} — refresh in a few seconds.")
    else:
        rec = pd.DataFrame(body["payload"]["records"])
        rec["sensor"] = rec["feature_id"].str.extract(r"^(sensor_\d{2}|setting_\d)")[0]
        grouped = rec.groupby("sensor")["signed_attribution"].sum().sort_values(key=abs)
        top = grouped.tail(10)
        fig = go.Figure(
            go.Bar(
                x=top.values,
                y=top.index,
                orientation="h",
                marker_color=[NEG if v < 0 else POS for v in top.values],
                text=[f"{v:+.1f}" for v in top.values],
                textposition="outside",
                textfont=dict(color=INK_2),
            )
        )
        fig.add_vline(x=0, line_color=AXIS, line_width=1)
        title = (
            f"Baseline {rec['baseline'].iloc[0]:.1f} → prediction {rec['prediction'].iloc[0]:.1f} "
            "cycles (signed sums per sensor)"
        )
        st.plotly_chart(
            style(fig, title, "contribution (cycles); red lowers RUL, blue raises it", "", 380),
            use_container_width=True,
        )
        with st.expander("Table view"):
            st.dataframe(top.rename("signed contribution (cycles)").round(3).reset_index())
        st.caption(
            "Attributions describe learned model associations on simulated data, "
            "not physical causes or maintenance instructions."
        )
