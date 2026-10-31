"""Student detail: support priority, weekly indicators against classmates, and why."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import PRIORITY_BADGE, PRIORITY_COLOUR, PRIORITY_HELP, ApiError, api, require_login, show_error

term, week = require_login()

key = st.session_state.get("student_key")
if not key:
    st.title("Student detail")
    st.info("Pick a student from **Home** or **My Sections**, or enter a student key.")
    key = st.text_input("Student key")
    if not key:
        st.stop()
    st.session_state["student_key"] = key

try:
    timeline = api(f"/students/{key}/timeline")
except ApiError as e:
    show_error(e)
    st.stop()

sections = [s for s in timeline["sections"] if s["term"] == term] or timeline["sections"]
labels = {s["subject_id"]: f"{s['subject_name']} ({s['section_id']})" for s in sections}
current = st.session_state.get("subject_id")
subject = st.selectbox("Subject", list(labels), format_func=labels.get,
                       index=list(labels).index(current) if current in labels else 0)
st.session_state["subject_id"] = subject
sec = next(s for s in sections if s["subject_id"] == subject)
df = pd.DataFrame(sec["weeks"])
df = df[df["week"] <= week]
now = df.iloc[-1]

# --- header --------------------------------------------------------------------
st.title(f"Student `{key[:10]}`")
st.caption(f"{sec['subject_name']} · {sec['section_id']} · end of week {week}. "
           "Students are shown by pseudonymous key only.")
c1, c2, c3, c4 = st.columns(4)
c1.markdown(f"#### {PRIORITY_BADGE.get(now['support_priority'], '—')}", help=PRIORITY_HELP)
c2.metric("Probability", f"{now['probability']:.0%}",
          delta=f"{(now['probability'] - df.iloc[-2]['probability']) * 100:+.0f} pts" if len(df) > 1 else None,
          delta_color="inverse", help="Calibrated estimate of heading for Fail or Withdrawal without support")
c3.metric("Projected final mark", f"{now['projected_mark']:.0f}",
          help=f"80% range {now['mark_low']:.0f}–{now['mark_high']:.0f}")
c4.metric("Likely range", f"{now['mark_low']:.0f}–{now['mark_high']:.0f}")

# --- reasons --------------------------------------------------------------------
try:
    explanation = api(f"/students/{key}/explain", subject=subject, week=week)["sections"][0]
except ApiError as e:
    explanation = None
    show_error(e)
if explanation:
    left, right = st.columns(2)
    with left:
        st.subheader("Why flagged")
        for r in explanation["why_flagged"] or [{"reason": "Nothing stands out this week."}]:
            st.markdown(f"- {r['reason']}")
    with right:
        st.subheader("What's going well")
        for r in explanation["going_well"] or [{"reason": "Nothing stands out this week."}]:
            st.markdown(f"- {r['reason']}")
    st.caption("Reasons come from the model's own explanation (SHAP) and describe observable behaviour only. "
               "Suggested actions and feedback arrive in Phase 8.")

# --- timeline ---------------------------------------------------------------------
st.subheader("Week by week")
fig = make_subplots(rows=2, cols=3, shared_xaxes=True, vertical_spacing=0.14, horizontal_spacing=0.06,
                    subplot_titles=["Probability", "Attendance (last 4 weeks)", "Latest assessment score",
                                    "Late and overdue assignments", "Online learning interactions",
                                    "Projected final mark"])
x = df["week"]


def band(row, col, lo, mid, hi, name):
    fig.add_trace(go.Scatter(x=x, y=df[hi], line_width=0, showlegend=False, hoverinfo="skip"), row, col)
    fig.add_trace(go.Scatter(x=x, y=df[lo], fill="tonexty", fillcolor="rgba(120,120,120,0.18)", line_width=0,
                             name="Class middle 50%", showlegend=(row, col) == (1, 2), hoverinfo="skip"), row, col)
    fig.add_trace(go.Scatter(x=x, y=df[mid], line=dict(color="grey", dash="dot"), name="Class median",
                             showlegend=(row, col) == (1, 2)), row, col)


fig.add_trace(go.Scatter(x=x, y=df["probability"], mode="lines+markers", name="Probability", showlegend=False,
                         line_color="#30638e",
                         marker=dict(color=[PRIORITY_COLOUR.get(p, "grey") for p in df["support_priority"]],
                                     size=9)), 1, 1)
band(1, 2, "section_p25_attendance_4w", "section_median_attendance_4w", "section_p75_attendance_4w", "att")
fig.add_trace(go.Scatter(x=x, y=df["attendance_4w"], mode="lines+markers", name="This student",
                         line_color="#30638e"), 1, 2)
band(1, 3, "section_p25_latest_score", "section_median_latest_score", "section_p75_latest_score", "score")
fig.add_trace(go.Scatter(x=x, y=df["latest_score"], mode="lines+markers", showlegend=False,
                         line_color="#30638e"), 1, 3)
fig.add_trace(go.Bar(x=x, y=df["late_submissions"], name="Submitted late", marker_color="#edae49"), 2, 1)
fig.add_trace(go.Bar(x=x, y=df["overdue_assignments"], name="Overdue now", marker_color="#d1495b"), 2, 1)
fig.add_trace(go.Scatter(x=x, y=df["section_median_clicks"], line=dict(color="grey", dash="dot"),
                         showlegend=False), 2, 2)
fig.add_trace(go.Scatter(x=x, y=df["clicks"], mode="lines+markers", showlegend=False, line_color="#30638e"), 2, 2)
fig.add_trace(go.Scatter(x=pd.concat([x, x[::-1]]), y=pd.concat([df["mark_high"], df["mark_low"][::-1]]),
                         fill="toself", fillcolor="rgba(48,99,142,0.15)", line_width=0, showlegend=False,
                         hoverinfo="skip"), 2, 3)
fig.add_trace(go.Scatter(x=x, y=df["projected_mark"], mode="lines+markers", showlegend=False,
                         line_color="#30638e"), 2, 3)
fig.add_hline(y=40, line=dict(color="#d1495b", dash="dash", width=1), row=2, col=3)
for c in (1, 2, 3):
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%", row=1, col=c)
fig.update_yaxes(range=[0, 100], row=2, col=3)
fig.update_layout(height=560, barmode="group", margin=dict(t=40, b=10, l=10, r=10),
                  legend=dict(orientation="h", y=-0.08))
fig.update_xaxes(range=[0.5, max(week, 2) + 0.5], dtick=2)
st.plotly_chart(fig, width="stretch")
st.caption("Grey band: middle 50% of this section that week. Dashed red line on projected mark: pass mark (40).")
