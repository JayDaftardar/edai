"""My Sections: the full weekly priority list for one section, with filters."""

import streamlit as st

from common import (
    PRIORITY_ORDER,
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
st.title("My sections")

try:
    sections = api("/sections", term=term, week=week)
except ApiError as e:
    show_error(e)
    st.stop()
if not sections:
    st.info("You have no sections in this term.")
    st.stop()

subjects = sorted({s["subject_id"] for s in sections})
c1, c2 = st.columns([1, 2])
subject = c1.selectbox("Subject", ["All"] + subjects)
pool = [s for s in sections if subject == "All" or s["subject_id"] == subject]
labels = {s["section_id"]: f"{s['section_id']} · {s['subject_name']} · {s['teacher_name']} "
                           f"({s['n_high']} High, {s['n_medium']} Medium)" for s in pool}
section_id = c2.selectbox("Section", list(labels), format_func=labels.get)

c1, c2, c3 = st.columns(3)
sec = next(s for s in pool if s["section_id"] == section_id)
c1.metric("Students", sec["n_students"])
c2.metric("High priority", sec["n_high"])
c3.metric("Medium priority", sec["n_medium"])

try:
    df = section_students(section_id, week)
except ApiError as e:
    show_error(e)
    st.stop()

priorities = st.multiselect("Support priority", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
df = df[df["support_priority"].isin(priorities)]
df = df.assign(order=df["support_priority"].map(PRIORITY_ORDER)).sort_values(
    ["order", "probability"], ascending=[True, False]).drop(columns="order").reset_index(drop=True)
df = review_filters(df, f"sec_{section_id}")
st.caption(f"{len(df)} students, week {week}. Select a row to open the student. Columns are sortable.")
row = priority_table(df, key=f"section_table_{section_id}")
if row is not None:
    open_student(row)
