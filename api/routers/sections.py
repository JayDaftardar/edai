"""Sections and their weekly support-priority lists."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from psycopg import Connection

from api.auth import User, check_section, current_user, log_access, section_scope
from api.db import current_model_version, current_term, get_conn
from api.schemas import SectionStudents, SectionSummary, StudentRow

router = APIRouter(prefix="/sections", tags=["sections"])


@router.get("", response_model=list[SectionSummary], summary="Sections visible to the current user")
def list_sections(term: str | None = Query(None, description="Default: the newest term"),
                  week: int | None = Query(None, ge=1, le=52, description="Default: latest week with predictions"),
                  user: User = Depends(current_user), conn: Connection = Depends(get_conn)):
    scope, params = section_scope(user)
    rows = conn.execute(f"""
        WITH s AS (
            SELECT s.section_id, s.subject_id, sub.name AS subject_name, s.term, s.teacher_id,
                   t.name AS teacher_name
            FROM core.sections s JOIN core.subjects sub USING (subject_id) JOIN core.teachers t USING (teacher_id)
            WHERE s.term = %(term)s AND {scope}
        ),
        wk AS (
            SELECT p.section_id, coalesce(%(week)s, max(p.week)) AS week
            FROM ml.predictions p JOIN s USING (section_id) WHERE p.model_version = %(v)s GROUP BY 1
        )
        SELECT s.*, wk.week,
               (SELECT count(*) FROM core.enrolments e WHERE e.section_id = s.section_id) AS n_students,
               count(*) FILTER (WHERE p.band = 'High')   AS n_high,
               count(*) FILTER (WHERE p.band = 'Medium') AS n_medium
        FROM s
        LEFT JOIN wk USING (section_id)
        LEFT JOIN ml.predictions p ON p.section_id = s.section_id AND p.week = wk.week AND p.model_version = %(v)s
        GROUP BY s.section_id, s.subject_id, s.subject_name, s.term, s.teacher_id, s.teacher_name, wk.week
        ORDER BY s.subject_id, s.section_id""",
                        {"term": term or current_term(conn), "week": week, "v": current_model_version(conn),
                         **params}).fetchall()
    return rows


@router.get("/{section_id}/students", response_model=SectionStudents,
            summary="Weekly support-priority list for a section")
def section_students(section_id: str, request: Request,
                     week: int | None = Query(None, ge=1, le=52, description="Default: latest week"),
                     user: User = Depends(current_user), conn: Connection = Depends(get_conn)):
    sec = check_section(conn, user, section_id)
    version = current_model_version(conn)
    if week is None:
        week = conn.execute("SELECT max(week) AS w FROM ml.predictions WHERE section_id = %s AND model_version = %s",
                            [section_id, version]).fetchone()["w"]
    if week is None:
        raise HTTPException(404, "No predictions for this section yet")
    rows = conn.execute("""
        SELECT p.student_key, p.band AS support_priority, p.prob AS probability,
               prev.band AS previous_priority, p.prob - prev.prob AS probability_change,
               coalesce((SELECT array_agg(e.reason ORDER BY e.rank) FROM ml.explanations e
                         WHERE e.prediction_id = p.prediction_id AND e.direction = 'risk' AND e.rank <= 2),
                        '{}') AS top_reasons,
               (SELECT array_agg(h.prob ORDER BY h.week) FROM ml.predictions h
                 WHERE h.student_key = p.student_key AND h.section_id = p.section_id
                   AND h.model_version = p.model_version AND h.week <= p.week) AS probability_trend,
               p.projected_mark, p.pi_low AS mark_low, p.pi_high AS mark_high,
               f.att_rate_4w AS attendance_4w, f.score_latest AS latest_score,
               f.n_late::int AS late_submissions, f.n_missing::int AS overdue_assignments,
               pr.profile,
               fb.verdict AS review_status, fb.week AS last_review_week,
               (SELECT count(*) FROM ml.interventions i WHERE i.student_key = p.student_key
                  AND i.section_id = p.section_id AND i.week <= p.week) AS actions_logged
        FROM ml.predictions p
        LEFT JOIN ml.profiles pr ON pr.prediction_id = p.prediction_id
        LEFT JOIN LATERAL (
            SELECT verdict, week FROM ml.feedback fb WHERE fb.student_key = p.student_key
               AND fb.section_id = p.section_id AND fb.week <= p.week ORDER BY fb.week DESC, fb.created_at DESC LIMIT 1
        ) fb ON TRUE
        LEFT JOIN ml.predictions prev ON prev.student_key = p.student_key AND prev.section_id = p.section_id
             AND prev.week = p.week - 1 AND prev.model_version = p.model_version
        LEFT JOIN features.weekly_snapshot f ON f.student_key = p.student_key AND f.section_id = p.section_id
             AND f.week = p.week
        WHERE p.section_id = %s AND p.week = %s AND p.model_version = %s
        ORDER BY p.prob DESC, p.student_key""", [section_id, week, version]).fetchall()
    log_access(conn, user, request, section_id=section_id, n_students=len(rows))
    return SectionStudents(**sec, week=week, model_version=version, students=[StudentRow(**r) for r in rows])
