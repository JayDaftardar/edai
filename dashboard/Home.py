"""LearnPulse dashboard: home. Run with `python tasks.py dashboard` (the API must be running)."""

import pandas as pd
import streamlit as st

from common import (
    ApiError,
    api,
    open_student,
    priority_table,
    require_login,
    review_filters,
    section_students,
    show_error,
)

term, week = require_login()
me = st.session_state["me"]

st.title("Students to check in with")
st.caption(f"{term}, week {week}. Support priority is a prompt for a conversation, never a label.")

try:
    sections = api("/sections", term=term, week=week)
except ApiError as e:
    show_error(e)
    st.stop()
if not sections:
    st.info("You have no sections in this term.")
    st.stop()

if me["role"] != "teacher" and len(sections) > 12:
    st.info(f"You can see {len(sections)} sections. The list below covers the busiest 12; "
            "use **My Sections** to open any section.")
    sections = sorted(sections, key=lambda s: -(s["n_high"] + s["n_medium"]))[:12]

students = pd.concat([section_students(s["section_id"], week) for s in sections], ignore_index=True)
if students.empty:
    st.info("No predictions for this week yet.")
    st.stop()

flagged = students[students["support_priority"] != "Low"]
new = flagged[flagged["previous_priority"].fillna("Low") == "Low"]
rising = students[students["probability_change"].fillna(0) >= 0.10]

c1, c2, c3, c4 = st.columns(4)
c1.metric("High priority", int((students["support_priority"] == "High").sum()))
c2.metric("Medium priority", int((students["support_priority"] == "Medium").sum()))
c3.metric("Newly flagged this week", len(new), help="High or Medium now, Low last week")
c4.metric("Rising by 10+ points", len(rising), help="Probability up at least 10 points since last week")

st.subheader("High and Medium priority")
only_new = st.toggle("Only newly flagged", value=False)
show = (new if only_new else flagged).copy()
show["order"] = show["support_priority"].map({"High": 0, "Medium": 1})
show = show.sort_values(["order", "probability"], ascending=[True, False]).drop(columns="order")
show = review_filters(show, "home")
st.caption("Select a row to open the student.")
row = priority_table(show.reset_index(drop=True), key="home_table", extra_cols=("subject",))
if row is not None:
    open_student(row)
