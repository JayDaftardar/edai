"""Student detail: support priority, weekly indicators against classmates, and why."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import (
    PRIORITY_BADGE,
    PRIORITY_COLOUR,
    PRIORITY_HELP,
    PROFILE_HELP,
    VERDICT_LABEL,
    ApiError,
    api,
    post,
    require_login,
    show_error,
)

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
    st.caption("Reasons come from the model's own explanation (SHAP) and describe observable behaviour only.")

if flash := st.session_state.pop("flash", None):
    st.success(flash)


def save(path: str, message: str, **body) -> None:
    try:
        post(path, student_key=key, section_id=sec["section_id"], week=week, **body)
    except ApiError as e:
        show_error(e)
        return
    st.session_state["flash"] = message
    st.rerun()


# --- suggested next steps, feedback, history ---------------------------------------------
try:
    rec = api(f"/students/{key}/recommendations", subject=subject, week=week)["sections"][0]
except ApiError as e:
    rec = None
    show_error(e)
if rec:
    st.subheader("Suggested next steps")
    if rec["profile"]:
        st.caption(f"Profile: **{rec['profile']}** ({rec['profile_confidence']:.0%} match). {PROFILE_HELP}.")
    if not rec["suggestions"]:
        st.caption("Low priority this week: no action suggested.")
    for s in rec["suggestions"]:
        with st.container(border=True):
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            c1.markdown(f"**{s['title']}**  \n{s['description']}  \n*Because:* {s['because']}")
            if c2.button("Log as done", key=f"log_{s['action']}"):
                save("/interventions", f"Logged: {s['title']}", action=s["action"])
    with st.expander("Log a different action"), st.form("other_action", clear_on_submit=True):
        what = st.text_input("What did you do?")
        when = st.date_input("Date")
        if st.form_submit_button("Log action") and what:
            save("/interventions", "Action logged", action="other", action_date=when.isoformat(), note=what)

    st.subheader("Your view on this flag")
    with st.form("feedback", clear_on_submit=True):
        verdict = st.radio("Does this match what you see?", list(VERDICT_LABEL), format_func=VERDICT_LABEL.get,
                           horizontal=True)
        note = st.text_input("Note (optional)")
        if st.form_submit_button("Save feedback", type="primary"):
            save("/feedback", "Feedback saved, thank you", verdict=verdict, note=note or None)

if rec and rec["suggestions"]:
    with st.expander("How outcomes compared for similar students (context, not proof)"):
        try:
            eff = api("/effectiveness", profile=rec["profile"])
        except ApiError:
            eff = None
        if eff is None:
            st.caption("No comparison available yet.")
        else:
            st.error(eff["how_to_read"], icon="⚠️")
            who = rec["profile"] or "All"
            labels = {"final_mark": "Final mark vs similar students (points)",
                      "fail_or_withdraw_pct": "Fail or withdraw vs similar students (pp)"}
            rows: dict[str, dict] = {}
            for r in eff["rows"]:
                if r["profile"] == who and r["action"] != "any" and r["n_pairs"] >= 20 and r["outcome"] in labels:
                    row = rows.setdefault(r["action_title"], {"Similar students acted on": r["n_pairs"]})
                    row[labels[r["outcome"]]] = f"{r['estimate']:+.1f} ({r['ci_low']:+.1f} to {r['ci_high']:+.1f})"
            if rows:
                st.table(pd.DataFrame(rows).T.rename_axis("Action"))
                st.caption(f"Students with profile **{who}** in {eff['term']}; 95% intervals. {eff['caveat']}")
            else:
                st.caption("Too few similar students were acted on to compare.")

try:
    study = api(f"/students/{key}/study-suggestions", subject=subject, week=week)["sections"][0]
except ApiError:
    study = None
if study and study["topics_available"]:
    st.subheader("Study suggestions to share")
    if not study["weak_topics"]:
        st.caption(study["note"])
    else:
        icon = {"practice": "✏️", "video": "🎬", "support": "🙋", "reading": "📖"}
        lines = []
        for w in study["weak_topics"]:
            with st.container(border=True):
                st.markdown(f"**{w['topic']}**  \n"
                            f"Quiz average {w['student_mean']:.0%} on this topic, against "
                            f"{w['class_mean']:.0%} for the class ({w['n_quizzes']} quizzes).")
                for r in w["resources"]:
                    note = f" *({r['note']})*" if r.get("note") else ""
                    st.markdown(f"{icon.get(r['kind'], '•')} {r['title']}{note}")
            lines.append(f"* {w['topic']} (you scored {w['student_mean']:.0%} here, the class "
                         f"{w['class_mean']:.0%}): " + "; ".join(r["title"] for r in w["resources"][:2]))
        draft = (f"Hi,\n\nLooking at your recent {study['subject_name']} quizzes, there are a couple of topics "
                 "where a little extra practice could really help:\n\n" + "\n".join(lines)
                 + "\n\nCome and see me if you'd like to go through any of it.\n")
        st.text_area("Draft message (edit before sharing; nothing is sent from here)", value=draft, height=190,
                     key=f"draft_{key}_{subject}_{week}")
        st.caption("These are suggestions for you to review. Students never see support priorities or scores "
                   "from this system, so share only what you choose.")
    if study["strongest_topic"]:
        st.caption(f"Going well: **{study['strongest_topic']}**.")

try:
    hist = api(f"/students/{key}/history", subject=subject)["sections"]
except ApiError:
    hist = []
events = [{"Week": f["week"], "Type": "Feedback", "What": VERDICT_LABEL[f["verdict"]], "Note": f["note"] or "",
           "By": f["teacher_id"], "Simulated": f["simulated"]} for h in hist for f in h["feedback"]]
events += [{"Week": a["week"], "Type": "Action", "What": a["action_title"], "Note": a["note"] or "",
            "By": a["teacher_id"], "Simulated": a["simulated"]} for h in hist for a in h["interventions"]]
events = [e for e in events if e["Week"] <= week]
if events:
    st.subheader("History")
    st.dataframe(pd.DataFrame(events).sort_values("Week", ascending=False), hide_index=True, width="stretch")

# --- trajectory: risk over the term with actions and hard weeks -------------------------------
st.subheader("Risk over the term")
try:
    hard_weeks = [w["week"] for w in api(f"/subjects/{subject}/trends", term=term)["weeks"] if w["hard_week_alert"]]
except ApiError:
    hard_weeks = []
traj = go.Figure(go.Scatter(
    x=df["week"], y=df["probability"], mode="lines+markers", line_color="#30638e", name="Probability",
    marker=dict(size=9, color=[PRIORITY_COLOUR.get(p, "grey") for p in df["support_priority"]]),
    hovertemplate="week %{x}: %{y:.0%}<extra></extra>"))
for w in hard_weeks:
    if w <= week:
        traj.add_vrect(x0=w - 0.5, x1=w + 0.5, fillcolor="#d1495b", opacity=0.12, line_width=0,
                       annotation_text="hard week", annotation_position="top left", annotation_font_size=10)
for a in (a for h in hist if h["section_id"] == sec["section_id"] for a in h["interventions"] if a["week"] <= week):
    traj.add_vline(x=a["week"], line_dash="dot", line_color="#2a9d8f")
    traj.add_annotation(x=a["week"], y=1.0, text=a["action_title"], textangle=-90, showarrow=False, yanchor="top",
                        xanchor="right", font=dict(size=10, color="#2a9d8f"))
traj.update_layout(height=300, margin=dict(t=10, b=10, l=10, r=10), yaxis=dict(range=[0, 1.02], tickformat=".0%"),
                   xaxis=dict(range=[0.5, max(week, 2) + 0.5], dtick=1, title="week"), showlegend=False)
st.plotly_chart(traj, width="stretch")
st.caption("Marker colour: support priority that week. Green dotted lines: actions logged. Red bands: weeks when "
           "the whole class's assessment results dipped (a hard week, not an individual change).")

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
