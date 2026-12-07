"""Access log (admin): who looked at which student's data, and when."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import ApiError, api, require_login, show_error

require_login()
st.title("Access log")

if st.session_state["me"]["role"] != "admin":
    st.info("This page is for administrators.")
    st.stop()

st.caption("Every read of student-level data through the API is recorded: who, when, which section and student. "
           "Students appear by pseudonymous key only. Use this to check that data is only viewed for teaching "
           "and support purposes.")
c1, c2, c3 = st.columns([1, 1, 2])
days = c1.selectbox("Period", [1, 7, 30, 90], index=2, format_func=lambda d: f"Last {d} days")
user = c2.text_input("User id", placeholder="e.g. T025")
student = c3.text_input("Student key", placeholder="full pseudonymous key")
try:
    log = api("/audit/access", days=days, user_id=user or None, student_key=student or None, limit=500)
except ApiError as e:
    show_error(e)
    st.stop()

if not log["entries"]:
    st.info("No reads recorded for this selection.")
    st.stop()

total = sum(s["reads"] for s in log["summary"])
m = st.columns(3)
m[0].metric("Reads", f"{total:,}")
m[1].metric("People reading", len(log["summary"]))
m[2].metric("Students read individually", sum(s["students"] for s in log["summary"]),
            help="Sum over people; the same student read by two people counts twice")

if log["by_day"]:
    day = pd.DataFrame(log["by_day"])
    fig = go.Figure(go.Bar(x=day["day"], y=day["reads"], marker_color="#30638e"))
    fig.update_layout(height=220, margin=dict(t=10, b=10, l=10, r=10), yaxis_title="reads")
    st.plotly_chart(fig, width="stretch")

st.subheader("By person")
summary = pd.DataFrame(log["summary"]).rename(columns={
    "user_id": "User", "name": "Name", "role": "Role", "reads": "Reads", "students": "Students", "sections": "Sections",
    "last_at": "Last read"})
st.dataframe(summary, hide_index=True, width="stretch")

st.subheader("Recent reads")
entries = pd.DataFrame(log["entries"])
entries["student_key"] = entries["student_key"].str[:10]
st.dataframe(entries[["at", "user_id", "role", "method", "path", "section_id", "student_key", "n_students", "status"]],
             hide_index=True, width="stretch")
st.caption(f"Showing the newest {len(entries)} of the matching reads.")
