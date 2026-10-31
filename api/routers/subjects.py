"""Subject-level cohort trends (aggregates only; no individual students)."""

from __future__ import annotations

import statistics

from fastapi import APIRouter, Depends, HTTPException, Query
from psycopg import Connection

from api.auth import User, current_user
from api.db import current_model_version, current_term, get_conn
from api.schemas import SubjectTrends, TrendPoint

router = APIRouter(prefix="/subjects", tags=["subjects"])

HARD_WEEK_DROP = 0.10  # assessment median this far below the subject's typical week -> alert


@router.get("/{subject_id}/trends", response_model=SubjectTrends, summary="Cohort trends per week for a subject")
def trends(subject_id: str, term: str | None = Query(None, description="Default: the newest term"),
           user: User = Depends(current_user), conn: Connection = Depends(get_conn)):
    term = term or current_term(conn)
    subj = conn.execute("""
        SELECT sub.name, count(s.section_id) AS n_sections, bool_or(s.teacher_id = %s) AS teaches
        FROM core.subjects sub LEFT JOIN core.sections s ON s.subject_id = sub.subject_id AND s.term = %s
        WHERE sub.subject_id = %s GROUP BY sub.name""", [user.user_id, term, subject_id]).fetchone()
    if subj is None or not subj["n_sections"]:
        raise HTTPException(404, "Subject not taught in that term")
    if not user.sees_all_sections and not subj["teaches"]:
        raise HTTPException(403, "You don't teach this subject this term")

    rows = conn.execute("""
        SELECT f.week, count(*) AS n_students,
               percentile_cont(0.25) WITHIN GROUP (ORDER BY f.att_rate_4w)  AS attendance_4w_p25,
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY f.att_rate_4w)  AS attendance_4w_median,
               percentile_cont(0.75) WITHIN GROUP (ORDER BY f.att_rate_4w)  AS attendance_4w_p75,
               percentile_cont(0.25) WITHIN GROUP (ORDER BY f.score_latest) AS latest_score_p25,
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY f.score_latest) AS latest_score_median,
               percentile_cont(0.75) WITHIN GROUP (ORDER BY f.score_latest) AS latest_score_p75,
               max(f.subject_week_median_pct)                               AS assessment_median_this_week,
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY f.clicks_wk)    AS clicks_median,
               sum(f.n_late) / nullif(sum(f.n_due), 0)                      AS late_share,
               avg((p.band <> 'Low')::int)                                  AS share_flagged
        FROM features.weekly_snapshot f
        LEFT JOIN ml.predictions p ON p.student_key = f.student_key AND p.section_id = f.section_id
             AND p.week = f.week AND p.model_version = %s
        WHERE f.subject_id = %s AND f.term = %s
        GROUP BY f.week ORDER BY f.week""", [current_model_version(conn), subject_id, term]).fetchall()
    medians = [r["assessment_median_this_week"] for r in rows if r["assessment_median_this_week"] is not None]
    typical = statistics.median(medians) if medians else None
    weeks = [TrendPoint(**r, hard_week_alert=bool(typical is not None and r["assessment_median_this_week"] is not None
                                                  and r["assessment_median_this_week"] < typical - HARD_WEEK_DROP))
             for r in rows]
    return SubjectTrends(subject_id=subject_id, subject_name=subj["name"], term=term,
                         n_sections=subj["n_sections"], weeks=weeks)
