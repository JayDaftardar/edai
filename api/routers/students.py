"""Per-student views: weekly timeline and explanations. Only sections the user may see are returned."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from psycopg import Connection

from api.auth import User, current_user, log_access, section_scope
from api.db import current_model_version, get_conn
from api.schemas import Reason, SectionExplanation, SectionTimeline, StudentExplanation, StudentTimeline

router = APIRouter(prefix="/students", tags=["students"])

SUBJECT_DOC = "Subject id (e.g. MATH101) to limit the response to one subject"


def visible_sections(conn: Connection, user: User, student_key: str, subject: str | None) -> list[dict]:
    """The student's enrolments the user may see. 404 (not 403) otherwise, so keys can't be probed."""
    scope, params = section_scope(user)
    rows = conn.execute(f"""
        SELECT s.section_id, s.subject_id, sub.name AS subject_name, s.term
        FROM core.enrolments e JOIN core.sections s USING (section_id) JOIN core.subjects sub USING (subject_id)
        WHERE e.student_key = %(sk)s AND (%(subject)s::text IS NULL OR s.subject_id = %(subject)s) AND {scope}
        ORDER BY s.term, s.subject_id""", {"sk": student_key, "subject": subject, **params}).fetchall()
    if not rows:
        raise HTTPException(404, "Student not found in your sections")
    return rows


def _reasons(rows: list[dict], direction: str) -> list[Reason]:
    return [Reason(**{k: v for k, v in r.items() if k != "direction"}) for r in rows if r["direction"] == direction]


@router.get("/{student_key}/timeline", response_model=StudentTimeline,
            summary="Weekly indicators and predictions, with section medians for comparison")
def timeline(student_key: str, request: Request, subject: str | None = Query(None, description=SUBJECT_DOC),
             user: User = Depends(current_user), conn: Connection = Depends(get_conn)):
    version = current_model_version(conn)
    out = []
    for sec in visible_sections(conn, user, student_key, subject):
        weeks = conn.execute("""
            WITH med AS (
                SELECT week,
                       percentile_cont(0.5) WITHIN GROUP (ORDER BY att_rate_4w)   AS section_median_attendance_4w,
                       percentile_cont(0.25) WITHIN GROUP (ORDER BY att_rate_4w)  AS section_p25_attendance_4w,
                       percentile_cont(0.75) WITHIN GROUP (ORDER BY att_rate_4w)  AS section_p75_attendance_4w,
                       percentile_cont(0.5) WITHIN GROUP (ORDER BY score_latest)  AS section_median_latest_score,
                       percentile_cont(0.25) WITHIN GROUP (ORDER BY score_latest) AS section_p25_latest_score,
                       percentile_cont(0.75) WITHIN GROUP (ORDER BY score_latest) AS section_p75_latest_score,
                       percentile_cont(0.5) WITHIN GROUP (ORDER BY clicks_wk)    AS section_median_clicks
                FROM features.weekly_snapshot WHERE section_id = %(sec)s GROUP BY week
            )
            SELECT f.week, f.att_rate_4w AS attendance_4w, f.att_rate_cum AS attendance_term,
                   f.score_latest AS latest_score, f.score_mean AS mean_score,
                   f.n_late::int AS late_submissions, f.n_missing::int AS overdue_assignments,
                   f.completion_rate, f.clicks_wk AS clicks, f.inactivity_days,
                   p.prob AS probability, p.band AS support_priority, p.projected_mark,
                   p.pi_low AS mark_low, p.pi_high AS mark_high, med.*
            FROM features.weekly_snapshot f
            LEFT JOIN ml.predictions p ON p.student_key = f.student_key AND p.section_id = f.section_id
                 AND p.week = f.week AND p.model_version = %(v)s
            LEFT JOIN med ON med.week = f.week
            WHERE f.student_key = %(sk)s AND f.section_id = %(sec)s
            ORDER BY f.week""", {"sk": student_key, "sec": sec["section_id"], "v": version}).fetchall()
        out.append(SectionTimeline(**sec, weeks=weeks))
        log_access(conn, user, request, section_id=sec["section_id"], student_key=student_key)
    return StudentTimeline(student_key=student_key, model_version=version, sections=out)


@router.get("/{student_key}/explain", response_model=StudentExplanation,
            summary="Why a student is flagged, and what's going well")
def explain(student_key: str, request: Request, subject: str | None = Query(None, description=SUBJECT_DOC),
            week: int | None = Query(None, ge=1, le=52, description="Default: latest week with a prediction"),
            user: User = Depends(current_user), conn: Connection = Depends(get_conn)):
    version = current_model_version(conn)
    out = []
    for sec in visible_sections(conn, user, student_key, subject):
        p = conn.execute("""
            SELECT prediction_id, week, prob AS probability, band AS support_priority, projected_mark,
                   pi_low AS mark_low, pi_high AS mark_high
            FROM ml.predictions
            WHERE student_key = %s AND section_id = %s AND model_version = %s AND (%s::int IS NULL OR week = %s)
            ORDER BY week DESC LIMIT 1""", [student_key, sec["section_id"], version, week, week]).fetchone()
        if p is None:
            continue
        reasons = conn.execute("""
            SELECT direction, rank, factor, reason, feature, raw_value AS value, shap_value AS contribution
            FROM ml.explanations WHERE prediction_id = %s ORDER BY direction DESC, rank""",
                               [p.pop("prediction_id")]).fetchall()
        out.append(SectionExplanation(
            section_id=sec["section_id"], subject_id=sec["subject_id"], subject_name=sec["subject_name"], **p,
            why_flagged=_reasons(reasons, "risk"), going_well=_reasons(reasons, "protective")))
        log_access(conn, user, request, section_id=sec["section_id"], student_key=student_key)
    if not out:
        raise HTTPException(404, "No prediction for that week")
    return StudentExplanation(student_key=student_key, model_version=version, sections=out)
