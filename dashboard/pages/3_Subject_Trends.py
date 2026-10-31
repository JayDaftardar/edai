"""Subject trends: how the whole cohort is doing week by week, with hard-week alerts."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import ApiError, api, require_login, show_error

term, week = require_login()
st.title("Subject trends")

try:
    sections = api("/sections", term=term, week=week)
except ApiError as e:
    show_error(e)
    st.stop()
subjects = {s["subject_id"]: s["subject_name"] for s in sections}
if not subjects:
    st.info("You have no subjects in this term.")
    st.stop()
subject = st.selectbox("Subject", sorted(subjects), format_func=lambda s: f"{s} · {subjects[s]}")

try:
    body = api(f"/subjects/{subject}/trends", term=term)
except ApiError as e:
    show_error(e)
    st.stop()
df = pd.DataFrame(body["weeks"])
df = df[df["week"] <= week]
st.caption(f"{body['n_sections']} section(s), {int(df['n_students'].iloc[0])} students, weeks 1–{week}. "
           "Aggregates only; no individual students on this page.")

alerts = df[df["hard_week_alert"]]
if len(alerts):
    weeks = ", ".join(str(w) for w in alerts["week"])
    st.error(f"**Hard week detected: week {weeks}.** The median score on that week's assessments was well below "
             "this subject's usual level for the whole cohort, which points to the material or the assessment rather "
             "than individual students.", icon="⚠️")
else:
    st.success("No cohort-wide hard week so far.")


def ribbon(lo, mid, hi, title, pct=True):
    fig = go.Figure([
        go.Scatter(x=df["week"], y=df[hi], line_width=0, showlegend=False, hoverinfo="skip"),
        go.Scatter(x=df["week"], y=df[lo], fill="tonexty", fillcolor="rgba(48,99,142,0.18)", line_width=0,
                   name="Middle 50%"),
        go.Scatter(x=df["week"], y=df[mid], mode="lines+markers", name="Median", line_color="#30638e"),
    ])
    for w in alerts["week"]:
        fig.add_vrect(x0=w - 0.5, x1=w + 0.5, fillcolor="#d1495b", opacity=0.15, line_width=0)
    fig.update_layout(title=title, height=300, margin=dict(t=40, b=10, l=10, r=10),
                      legend=dict(orientation="h", y=-0.2))
    if pct:
        fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    return fig


c1, c2 = st.columns(2)
c1.plotly_chart(ribbon("attendance_4w_p25", "attendance_4w_median", "attendance_4w_p75",
                       "Attendance (last 4 weeks)"), width="stretch")
c2.plotly_chart(ribbon("latest_score_p25", "latest_score_median", "latest_score_p75",
                       "Latest assessment score"), width="stretch")

c1, c2 = st.columns(2)
fig = go.Figure(go.Bar(x=df["week"], y=df["assessment_median_this_week"],
                       marker_color=["#d1495b" if a else "#30638e" for a in df["hard_week_alert"]]))
fig.update_layout(title="Median score on this week's assessments (red = hard week)", height=300,
                  margin=dict(t=40, b=10, l=10, r=10))
fig.update_yaxes(tickformat=".0%", range=[0, 1])
c1.plotly_chart(fig, width="stretch")
fig = go.Figure([go.Bar(x=df["week"], y=df["share_flagged"], name="High or Medium priority",
                        marker_color="#edae49"),
                 go.Scatter(x=df["week"], y=df["late_share"], name="Late submissions", mode="lines+markers",
                            line_color="#d1495b")])
fig.update_layout(title="Share of students flagged, and late-submission rate", height=300,
                  margin=dict(t=40, b=10, l=10, r=10), legend=dict(orientation="h", y=-0.2))
fig.update_yaxes(tickformat=".0%")
c2.plotly_chart(fig, width="stretch")

st.subheader("Week × indicator")
cols = {"attendance_4w_median": "Attendance", "latest_score_median": "Latest score",
        "assessment_median_this_week": "This week's assessments", "clicks_median": "Online activity",
        "late_share": "Late submissions", "share_flagged": "Flagged"}
heat = df.set_index("week")[list(cols)].rename(columns=cols).T
# Each row scaled to its own term average, so "worse than usual" reads the same way in every row.
z = heat.sub(heat.mean(axis=1), axis=0).div(heat.std(axis=1).replace(0, 1), axis=0)
z.loc[["Late submissions", "Flagged"]] *= -1  # higher is worse for these two
fig = px.imshow(z, color_continuous_scale="RdBu", zmin=-2.5, zmax=2.5, aspect="auto",
                labels=dict(x="Week", y="", color="vs usual"))
fig.update_traces(text=heat.round(2).to_numpy(), texttemplate="%{text}", hovertemplate="%{y}, week %{x}: %{text}")
fig.update_layout(height=320, margin=dict(t=10, b=10, l=10, r=10), coloraxis_showscale=False)
st.plotly_chart(fig, width="stretch")
st.caption("Red = worse than this subject's usual week, blue = better. Values shown in each cell.")
