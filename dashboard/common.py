"""Shared dashboard pieces: login, term/week sidebar, cached API calls, wording and colours."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import api_client
from api_client import ApiError

DEMO_TOKENS = Path(__file__).resolve().parents[1] / "data" / "demo_tokens.json"

# Wording guide (docs/wording_guide.md): talk about support priority and check-ins, never label students.
PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}
PRIORITY_BADGE = {"High": ":red-badge[High priority]", "Medium": ":orange-badge[Medium priority]",
                  "Low": ":green-badge[Low priority]"}
PRIORITY_COLOUR = {"High": "#d1495b", "Medium": "#edae49", "Low": "#66a182"}
PRIORITY_HELP = ("Support priority suggests who to check in with first. It is a prompt for a conversation, "
                 "not a label, a grade or a prediction of the student's ability.")


@st.cache_data(ttl=60, show_spinner=False)
def _cached(path: str, token: str, params: tuple) -> dict | list:
    return api_client.get(path, token, **dict(params))


def api(path: str, **params):
    """GET through the API with the signed-in user's token (cached for 60 s)."""
    return _cached(path, st.session_state["token"], tuple(sorted(params.items())))


def post(path: str, **body):
    """POST with the signed-in user's token, then drop cached reads so the change shows immediately."""
    out = api_client.post(path, st.session_state["token"], body)
    _cached.clear()
    return out


VERDICT_LABEL = {"agree": "Agree", "already_aware": "Already aware", "disagree": "Disagree",
                 "not_relevant": "Not relevant"}
PROFILE_HELP = "Behaviour profile: a hint for choosing a first action, not a diagnosis"


def demo_users() -> list[dict]:
    try:
        return json.loads(DEMO_TOKENS.read_text())
    except (OSError, ValueError):
        return []


def login() -> bool:
    """Login form; returns True once a valid token is in the session."""
    if st.session_state.get("token"):
        return True
    st.title("LearnPulse")
    st.caption("Spot students who may need academic support early, see why, and decide how to help.")
    users = demo_users()
    with st.form("login"):
        if users:
            labels = [f"{u['name']} ({u['role']}{', ' + u['label'] if u.get('label') else ''})" for u in users]
            choice = st.radio("Sign in as a demo user", range(len(users)), format_func=lambda i: labels[i])
        else:
            st.info("No demo users yet. Run `python tasks.py tokens demo`, or paste a token below.")
            choice = None
        pasted = st.text_input("…or paste an API token", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if not submitted:
        return False
    user = users[choice] if (choice is not None and not pasted) else {"token": pasted}
    try:
        me = api_client.get("/me", user["token"])
    except ApiError as e:
        st.error("Sign-in failed: " + e.detail)
        return False
    st.session_state.update(token=user["token"], me=me)
    if user.get("term"):  # demo users can open on a specific term/week
        st.session_state.update(term=user["term"], week=user.get("week"))
    if user.get("student_key"):  # ... and on a specific student for the Student Detail page
        st.session_state.update(student_key=user["student_key"], subject_id=user.get("subject_id"))
    st.rerun()


def sidebar() -> tuple[str, int]:
    """Signed-in user, term and week (replay) selectors. Returns (term, week)."""
    me = st.session_state["me"]
    terms = api("/terms")
    with st.sidebar:
        st.markdown(f"**{me['name']}**  \n{me['role'].title()} · `{me['user_id']}`")
        names = [t["term"] for t in terms]
        default = names.index(st.session_state["term"]) if st.session_state.get("term") in names else 0
        term = st.selectbox("Term", names, index=default)
        info = terms[names.index(term)]
        last = info["latest_week"] or info["weeks"]
        week = st.session_state.get("week") if term == st.session_state.get("term") else None
        week = st.slider("Week", 1, last, min(week or last, last),
                         help="Replay the term: everything shown is what was known at the end of this week.")
        st.session_state.update(term=term, week=week)
        st.caption(f"Term starts {info['start_date']}")
        if st.button("Sign out"):
            st.session_state.clear()
            st.cache_data.clear()
            st.rerun()
    return term, week


def require_login() -> tuple[str, int] | None:
    st.set_page_config(page_title="LearnPulse", page_icon="📈", layout="wide")
    if not login():
        st.stop()
    try:
        return sidebar()
    except ApiError as e:
        show_error(e)
        st.stop()


def show_error(e: ApiError) -> None:
    if e.status == 401:
        st.session_state.clear()
        st.error("Your session has expired. Please sign in again.")
    elif e.status in (403, 404):
        st.warning(e.detail)
    else:
        st.error(e.detail)


def section_students(section_id: str, week: int) -> pd.DataFrame:
    body = api(f"/sections/{section_id}/students", week=week)
    df = pd.DataFrame(body["students"])
    if df.empty:
        return df
    return df.assign(section_id=section_id, subject_id=body["subject_id"], subject_name=body["subject_name"])


def review_filters(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """'Not yet reviewed' and profile filters for a priority list."""
    c1, c2 = st.columns([1, 2])
    if c1.toggle("Only not yet reviewed", key=f"{key}_unreviewed"):
        df = df[df["review_status"].isna()]
    profiles = sorted(df["profile"].dropna().unique())
    chosen = c2.multiselect("Profile", profiles, default=profiles, key=f"{key}_profiles", help=PROFILE_HELP)
    if profiles and set(chosen) != set(profiles):
        df = df[df["profile"].isin(chosen)]
    return df.reset_index(drop=True)


def priority_table(df: pd.DataFrame, key: str, extra_cols: tuple[str, ...] = ()):
    """Sortable student list with sparklines. Returns the selected row (Series) or None."""
    if df.empty:
        st.info("No students to show.")
        return None
    view = pd.DataFrame({
        "Priority": df["support_priority"],
        "Student": df["student_key"].str[:10],
        **({"Subject": df["subject_id"]} if "subject" in extra_cols else {}),
        "Probability": (df["probability"] * 100).round(0),
        "Change": (df["probability_change"] * 100).round(0),
        "Trend": df["probability_trend"],
        "Why flagged": df["top_reasons"].apply(lambda r: " · ".join(r) if r else "—"),
        "Projected mark": df.apply(lambda r: f"{r['projected_mark']:.0f} ({r['mark_low']:.0f}–{r['mark_high']:.0f})"
                                   if pd.notna(r["projected_mark"]) else "—", axis=1),
        "Profile": df["profile"].fillna("—"),
        "Reviewed": df.apply(lambda r: f"{VERDICT_LABEL[r['review_status']]} (wk {int(r['last_review_week'])})"
                             if isinstance(r["review_status"], str) else "Not yet", axis=1),
        "Actions": df["actions_logged"],
        "Attendance (4 wk)": df["attendance_4w"] * 100,
        "Late": df["late_submissions"],
        "Overdue": df["overdue_assignments"],
    })
    event = st.dataframe(
        view, key=key, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        column_config={
            "Priority": st.column_config.TextColumn(help=PRIORITY_HELP),
            "Probability": st.column_config.ProgressColumn(
                "Probability", min_value=0, max_value=100, format="%d%%",
                help="Calibrated estimate that the student is heading for Fail or Withdrawal without support"),
            "Change": st.column_config.NumberColumn(format="%+d pts", help="Change since last week"),
            "Trend": st.column_config.LineChartColumn("Trend", y_min=0, y_max=1, help="Probability, week by week"),
            "Attendance (4 wk)": st.column_config.NumberColumn(format="%.0f%%"),
            "Profile": st.column_config.TextColumn(help=PROFILE_HELP),
            "Reviewed": st.column_config.TextColumn(help="Your latest feedback on this student, up to this week"),
            "Actions": st.column_config.NumberColumn(help="Actions logged so far"),
        })
    rows = event.selection.rows
    return df.iloc[rows[0]] if rows else None


def open_student(row) -> None:
    st.session_state.update(student_key=row["student_key"], subject_id=row["subject_id"])
    st.switch_page("pages/2_Student_Detail.py")
