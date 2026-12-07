"""Bias monitoring (admin): are groups of students flagged and served differently, and could a model input be
standing in for a protected attribute? Reads aggregates only; individual demographics are never shown."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import ApiError, api, require_login, show_error

require_login()
st.title("Bias monitoring")

if st.session_state["me"]["role"] != "admin":
    st.info("This page is for administrators.")
    st.stop()
try:
    runs = api("/fairness/latest")["runs"]
except ApiError as e:
    show_error(e)
    st.stop()
if not runs:
    st.info("No fairness runs yet. Run `python tasks.py fairness`.")
    st.stop()

ATTRS = {"gender": "Gender", "age_band": "Age band", "disability": "Disability",
         "deprivation_band": "Deprivation band", "commuter": "Commuter"}
ALERT_LABEL = {"flag_rate_gap": "Flagged more or less often", "recall_gap": "Support needs found unevenly",
               "fpr_gap": "False alarms unevenly spread", "calibration_gap": "Probabilities miscalibrated",
               "proxy_smd": "A model input differs strongly between groups",
               "proxy_joint_auc": "Model inputs can predict group membership"}
MIN_SUPPORT = 400  # mirrors ml/fairness.py: smaller groups are shown but too noisy to alert on

st.caption("Student groups are **never model inputs**. They are used only here, to check whether predictions "
           "treat groups differently. Everything shown is aggregated.")

labels = {f"{r['term']} · {r['scenario']} · {r['model_version']}": r for r in runs}
choice = st.selectbox("Run", list(labels), help="Newest run for each model version, term and scenario")
run = labels[choice]
groups = pd.DataFrame([{"attr": g["group_attr"], "group": g["group"], "rows": g["n_rows"], **g["metrics"]}
                       for g in run["groups"]])
st.caption(f"Weeks pooled: {run['weeks']} · run {run['created_at'][:16].replace('T', ' ')}")

# --- alerts -------------------------------------------------------------------------------------------
if run["alerts"]:
    st.error(f"**{len(run['alerts'])} alert(s)** on this run", icon="🚩")
    for a in run["alerts"]:
        st.markdown(f"- **{ATTRS[a['group_attr']]}: {ALERT_LABEL.get(a['metric'], a['metric'])}.** {a['detail']} "
                    f"(value {a['gap']:+.2f}, alert level {a['threshold']:.2f})")
else:
    st.success("No alerts: no group is flagged, found or served differently beyond the alert levels, and no "
               "model input stands in for a protected attribute.")

# --- group comparison -----------------------------------------------------------------------------------
st.subheader("Compare groups")
attr = st.radio("Attribute", list(ATTRS), format_func=ATTRS.get, horizontal=True)
g = groups[groups["attr"] == attr].copy()
g["supported"] = g["n_enrol"] >= MIN_SUPPORT
if (~g["supported"]).any():
    st.caption("Groups under 400 enrolments are shown greyed: too small to measure reliably, so they cannot raise "
               "alerts. " + ", ".join(g.loc[~g["supported"], "group"]))

METRICS = {"flag_rate": "Flagged (High or Medium)", "recall": "Support needs found (recall)",
           "fpr": "False alarms (students who didn't need support)", "mean_pred": "Mean predicted probability",
           "observed_rate": "Observed need for support"}
bars = go.Figure()
for m, label in METRICS.items():
    bars.add_trace(go.Bar(name=label, x=g["group"], y=g[m], marker_opacity=[1 if s else 0.35 for s in g["supported"]]))
bars.update_layout(barmode="group", height=340, margin=dict(t=10, b=10, l=10, r=10),
                   legend=dict(orientation="h", y=-0.25), yaxis=dict(tickformat=".0%", range=[0, 1]))
st.plotly_chart(bars, width="stretch")

st.markdown("**Each group compared with everyone else** (family-wise 95% interval; a gap only counts when its "
            "interval excludes 0 and it passes the alert level)")
metric = st.radio("Measure", ["flag", "recall", "fpr"], horizontal=True,
                  format_func={"flag": "Flag rate", "recall": "Recall", "fpr": "False-positive rate"}.get)
tol = {"flag": 0.05, "recall": 0.10, "fpr": 0.05}[metric]
fig = go.Figure(go.Scatter(
    x=g[f"{metric}_gap_vs_rest"], y=g["group"], mode="markers", marker=dict(size=10, color="#30638e"),
    error_x=dict(type="data", symmetric=False, array=g[f"{metric}_gap_hi"] - g[f"{metric}_gap_vs_rest"],
                 arrayminus=g[f"{metric}_gap_vs_rest"] - g[f"{metric}_gap_lo"], color="#30638e")))
fig.add_vline(x=0, line_color="grey")
for x in (-tol, tol):
    fig.add_vline(x=x, line_dash="dash", line_color="#d1495b")
fig.update_layout(height=60 + 48 * len(g), margin=dict(t=10, b=30, l=10, r=10),
                  xaxis=dict(title="gap vs everyone else (dashed = alert level)", zeroline=False))
st.plotly_chart(fig, width="stretch")

percent = ["Flagged", "Recall", "False alarms", "Precision", "Predicted", "Observed"]
table = g[["group", "n_enrol", "flag_rate", "recall", "fpr", "precision", "mean_pred", "observed_rate"]].rename(
    columns={"group": "Group", "n_enrol": "Enrolments", "flag_rate": "Flagged", "recall": "Recall",
             "fpr": "False alarms", "precision": "Precision", "mean_pred": "Predicted", "observed_rate": "Observed"})
table[percent] = table[percent] * 100
st.dataframe(table, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.1f%%") for c in percent})

# --- proxy audit ----------------------------------------------------------------------------------------
st.subheader("Could a model input stand in for this attribute?")
proxy = pd.DataFrame(run["proxy"])
p = proxy[proxy["group_attr"] == attr]
auc = p[p["metric"] == "joint_auc"]["value"]
smd = p[p["metric"] == "smd"].sort_values("value", ascending=False).head(10)
c1, c2 = st.columns([1, 3])
if len(auc):
    c1.metric("Can the inputs predict it?", f"AUC {auc.iloc[0]:.2f}", help="0.50 means the model inputs carry no "
              "signal about this attribute; 0.60 or more raises an alert")
if len(smd):
    fig = go.Figure(go.Bar(x=smd["value"], y=smd["feature"], orientation="h",
                           marker_color=["#d1495b" if v >= 0.30 else "#9fb7cc" for v in smd["value"]]))
    fig.add_vline(x=0.30, line_dash="dash", line_color="#d1495b")
    fig.update_layout(height=320, margin=dict(t=10, b=10, l=10, r=10), yaxis=dict(autorange="reversed"),
                      xaxis=dict(title="difference between groups (standard deviations; dashed = alert level)"))
    c2.plotly_chart(fig, width="stretch")

# --- before / after ---------------------------------------------------------------------------------------
pairs = [(r, o) for r in runs for o in runs if o["term"] == r["term"] and r["scenario"].startswith("bias-on")
         and o["scenario"] == r["scenario"].replace("bias-on", "bias-on + mitigation", 1)]
if pairs:
    st.subheader("Mitigation: before and after")
    for before, after in pairs:
        st.markdown(f"- **{before['term']}** ({before['scenario']}): {before['model_version']} raised "
                    f"{len(before['alerts'])} alert(s); the model retrained without the flagged inputs "
                    f"({after['model_version']}) raises {len(after['alerts'])}.")
    st.caption("Method, held-out check and the accuracy cost: docs/fairness.md.")
