"""Phase 8: suggested actions, teacher feedback and logged interventions."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from psycopg import Connection

from api.auth import User, check_section, current_user, log_access, require_role
from api.db import current_model_version, current_term, get_conn
from api.routers.students import SUBJECT_DOC, visible_sections
from api.schemas import (
    FeedbackIn,
    FeedbackOut,
    FeedbackSummary,
    InterventionIn,
    InterventionOut,
    SectionHistory,
    SectionRecommendations,
    StudentHistory,
    StudentRecommendations,
    Suggestion,
)
from ml import playbook

router = APIRouter(tags=["actions"])

AGREEING = ("agree", "already_aware")


def _prediction(conn: Connection, student_key: str, section_id: str, week: int | None, version: str) -> dict:
    row = conn.execute("""
        SELECT prediction_id, week, prob AS probability, band AS support_priority FROM ml.predictions
        WHERE student_key = %s AND section_id = %s AND model_version = %s AND (%s::int IS NULL OR week = %s)
        ORDER BY week DESC LIMIT 1""", [student_key, section_id, version, week, week]).fetchone()
    if row is None:
        raise HTTPException(404, "No prediction for that student, section and week")
    return row


def _enrolled_and_visible(conn: Connection, user: User, student_key: str, section_id: str) -> dict:
    sec = check_section(conn, user, section_id)
    if not conn.execute("SELECT 1 FROM core.enrolments WHERE student_key = %s AND section_id = %s",
                        [student_key, section_id]).fetchone():
        raise HTTPException(404, "Student not enrolled in that section")
    return sec


@router.get("/students/{student_key}/recommendations", response_model=StudentRecommendations,
            summary="Suggested actions, each with the reason it is suggested")
def recommendations(student_key: str, request: Request, subject: str | None = Query(None, description=SUBJECT_DOC),
                    week: int | None = Query(None, ge=1, le=52, description="Default: latest week"),
                    user: User = Depends(current_user), conn: Connection = Depends(get_conn)):
    version = current_model_version(conn)
    out = []
    for sec in visible_sections(conn, user, student_key, subject):
        try:
            p = _prediction(conn, student_key, sec["section_id"], week, version)
        except HTTPException:
            continue
        prof = conn.execute("SELECT profile, confidence FROM ml.profiles WHERE prediction_id = %s",
                            [p["prediction_id"]]).fetchone() or {"profile": None, "confidence": None}
        suggestions = []
        if p["support_priority"] != "Low":
            reasons = [playbook.Reason(r["factor"], r["rank"], r["reason"]) for r in conn.execute(
                "SELECT factor, rank, reason FROM ml.explanations WHERE prediction_id = %s AND direction = 'risk'"
                " ORDER BY rank", [p["prediction_id"]])]
            suggestions = [Suggestion(**s) for s in playbook.recommend(
                reasons, prof["profile"], p["support_priority"], prof["confidence"] or 1.0)]
        out.append(SectionRecommendations(
            section_id=sec["section_id"], subject_id=sec["subject_id"], subject_name=sec["subject_name"],
            week=p["week"], support_priority=p["support_priority"], probability=p["probability"],
            profile=prof["profile"], profile_confidence=prof["confidence"], suggestions=suggestions))
        log_access(conn, user, request, section_id=sec["section_id"], student_key=student_key)
    if not out:
        raise HTTPException(404, "No prediction for that week")
    return StudentRecommendations(student_key=student_key, model_version=version, sections=out)


def _feedback_rows(conn, where: str, params: list) -> list[dict]:
    return conn.execute(f"""
        SELECT feedback_id, student_key, section_id, week, model_version, support_priority, probability, teacher_id,
               verdict, note, simulated, created_at
        FROM ml.feedback WHERE {where} ORDER BY week DESC, created_at DESC""", params).fetchall()


def _intervention_rows(conn, where: str, params: list) -> list[dict]:
    titles = playbook.action_titles()
    rows = conn.execute(f"""
        SELECT intervention_id, student_key, section_id, week, action, action_date, teacher_id, note, simulated,
               created_at
        FROM ml.interventions WHERE {where} ORDER BY week DESC, created_at DESC""", params).fetchall()
    return [{**r, "action_title": titles.get(r["action"], "Other")} for r in rows]


@router.post("/feedback", response_model=FeedbackOut, status_code=201,
             summary="Record a teacher's judgement on a prediction")
def post_feedback(body: FeedbackIn, request: Request, user: User = Depends(current_user),
                  conn: Connection = Depends(get_conn)):
    _enrolled_and_visible(conn, user, body.student_key, body.section_id)
    version = current_model_version(conn)
    p = _prediction(conn, body.student_key, body.section_id, body.week, version)
    (fid,) = conn.execute("""
        INSERT INTO ml.feedback (student_key, section_id, week, model_version, prediction_id, support_priority,
                                 probability, teacher_id, verdict, note)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING feedback_id""",
                          [body.student_key, body.section_id, p["week"], version, p["prediction_id"],
                           p["support_priority"], p["probability"], user.user_id, body.verdict,
                           body.note]).fetchone().values()
    log_access(conn, user, request, section_id=body.section_id, student_key=body.student_key, code=201)
    return _feedback_rows(conn, "feedback_id = %s", [fid])[0]


@router.post("/interventions", response_model=InterventionOut, status_code=201,
             summary="Log an action taken (or arranged) for a student")
def post_intervention(body: InterventionIn, request: Request, user: User = Depends(current_user),
                      conn: Connection = Depends(get_conn)):
    _enrolled_and_visible(conn, user, body.student_key, body.section_id)
    if body.action != "other" and body.action not in playbook.action_titles():
        raise HTTPException(422, f"Unknown action {body.action!r}; use a playbook action id or 'other'")
    week = body.week or _prediction(conn, body.student_key, body.section_id, None,
                                    current_model_version(conn))["week"]
    (iid,) = conn.execute("""
        INSERT INTO ml.interventions (student_key, section_id, week, action, action_date, teacher_id, note)
        VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING intervention_id""",
                          [body.student_key, body.section_id, week, body.action, body.action_date or date.today(),
                           user.user_id, body.note]).fetchone().values()
    log_access(conn, user, request, section_id=body.section_id, student_key=body.student_key, code=201)
    return _intervention_rows(conn, "intervention_id = %s", [iid])[0]


@router.get("/students/{student_key}/history", response_model=StudentHistory,
            summary="Feedback given and actions logged for a student")
def history(student_key: str, request: Request, subject: str | None = Query(None, description=SUBJECT_DOC),
            user: User = Depends(current_user), conn: Connection = Depends(get_conn)):
    out = []
    for sec in visible_sections(conn, user, student_key, subject):
        where, params = "student_key = %s AND section_id = %s", [student_key, sec["section_id"]]
        out.append(SectionHistory(**{k: sec[k] for k in ("section_id", "subject_id", "subject_name")},
                                  feedback=_feedback_rows(conn, where, params),
                                  interventions=_intervention_rows(conn, where, params)))
        log_access(conn, user, request, section_id=sec["section_id"], student_key=student_key)
    return StudentHistory(student_key=student_key, sections=out)


@router.get("/model/feedback", response_model=FeedbackSummary, summary="Teacher agreement with the model (admin)")
def feedback_summary(term: str | None = Query(None, description="Default: the newest term"),
                     _: User = Depends(require_role("admin")), conn: Connection = Depends(get_conn)):
    version, term = current_model_version(conn), term or current_term(conn)
    scope = "f.model_version = %(v)s AND s.term = %(term)s"
    weeks = conn.execute(f"""
        SELECT f.week, count(*) AS n,
               count(*) FILTER (WHERE verdict = 'agree') AS agree,
               count(*) FILTER (WHERE verdict = 'already_aware') AS already_aware,
               count(*) FILTER (WHERE verdict = 'disagree') AS disagree,
               count(*) FILTER (WHERE verdict = 'not_relevant') AS not_relevant
        FROM ml.feedback f JOIN core.sections s USING (section_id) WHERE {scope}
        GROUP BY f.week ORDER BY f.week""", {"v": version, "term": term}).fetchall()

    def agreement(r):
        judged = r["agree"] + r["already_aware"] + r["disagree"]
        return (r["agree"] + r["already_aware"]) / judged if judged else None

    total = {k: sum(r[k] for r in weeks) for k in ("n", "agree", "already_aware", "disagree", "not_relevant")}
    sim = conn.execute(f"SELECT avg(simulated::int) AS s FROM ml.feedback f JOIN core.sections s USING (section_id)"
                       f" WHERE {scope}", {"v": version, "term": term}).fetchone()["s"]
    cases = conn.execute(f"""
        SELECT f.student_key, f.section_id, f.week, f.support_priority, f.probability, f.teacher_id, f.note,
               f.simulated, f.created_at
        FROM ml.feedback f JOIN core.sections s USING (section_id)
        WHERE {scope} AND f.verdict = 'disagree' ORDER BY f.created_at DESC, f.week DESC LIMIT 50""",
                         {"v": version, "term": term}).fetchall()
    return FeedbackSummary(model_version=version, term=term, agreement=agreement(total), n=total["n"],
                           simulated_share=sim, by_week=[{**r, "agreement": agreement(r)} for r in weeks],
                           disagree_cases=cases)
