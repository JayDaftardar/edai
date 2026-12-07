"""Phase 10: how outcomes compared for similar students, and personalised study suggestions."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from psycopg import Connection

from api.auth import User, current_user, log_access
from api.db import get_conn
from api.routers.students import SUBJECT_DOC, visible_sections
from api.schemas import (
    Effectiveness,
    EffectivenessRow,
    SectionStudy,
    StudentStudy,
    StudyResource,
    WeakTopic,
)
from ml import playbook, study
from ml.effectiveness import CAVEAT

router = APIRouter(tags=["enhancements"])

PUBLIC_OUTCOME = {"at_risk_pct": "fail_or_withdraw_pct"}   # stored name -> neutral public name (wording guide)

HOW_TO_READ = (
    "Weak evidence. These compare students who received an action with similar students who did not. Teachers "
    "usually help students who are already getting worse, so the comparison makes help look less effective than it "
    "is: in this demo's synthetic data, where the true effects are known, the same comparison showed every action "
    "as harmful even though each one helped (docs/intervention_effectiveness.md). A negative number does not mean "
    "an action did not help. Use it as background only: never to rank actions or decide that one 'works'.")


@router.get("/effectiveness", response_model=Effectiveness,
            summary="How outcomes compared for students who received each action and similar students who did not")
def effectiveness(term: str | None = Query(None, description="Default: the term with the newest analysis"),
                  profile: str | None = Query(None, description="Behaviour profile ('All' rows always included)"),
                  _: User = Depends(current_user), conn: Connection = Depends(get_conn)):
    run = conn.execute("""
        SELECT run_id, term, model_version, created_at FROM ml.intervention_effects
        WHERE (%(term)s::text IS NULL OR term = %(term)s) ORDER BY created_at DESC LIMIT 1""",
                       {"term": term}).fetchone()
    if run is None:
        raise HTTPException(404, "No intervention analysis available yet")
    rows = conn.execute("""
        SELECT action, profile, outcome, n_treated, n_pairs, estimate, ci_low, ci_high FROM ml.intervention_effects
        WHERE run_id = %s AND profile IN ('All', %s) ORDER BY action, profile, outcome""",
                        [run["run_id"], profile or "All"]).fetchall()
    titles = playbook.action_titles() | {"any": "Any action"}
    return Effectiveness(
        term=run["term"], model_version=run["model_version"], run_at=run["created_at"], profile=profile,
        evidence_quality="low", caveat=CAVEAT, how_to_read=HOW_TO_READ,
        rows=[EffectivenessRow(**{**r, "outcome": PUBLIC_OUTCOME.get(r["outcome"], r["outcome"])},
                               action_title=titles.get(r["action"], r["action"])) for r in rows])


@router.get("/students/{student_key}/study-suggestions", response_model=StudentStudy,
            summary="Topics the student is weakest on, with resources the teacher may share")
def study_suggestions(student_key: str, request: Request, subject: str | None = Query(None, description=SUBJECT_DOC),
                      week: int = Query(16, ge=1, le=52, description="Use quizzes up to this week"),
                      user: User = Depends(current_user), conn: Connection = Depends(get_conn)):
    out = []
    for sec in visible_sections(conn, user, student_key, subject):
        quizzes = pd.DataFrame(conn.execute("""
            SELECT a.student_key, t.topic, (a.score / a.max_score)::float8 AS pct
            FROM core.assessments a
            JOIN core.assessment_topics t ON t.subject_id = %s AND t.assessment_id = a.assessment_id
            WHERE a.section_id = %s AND a.type = 'quiz' AND a.score IS NOT NULL AND a.week <= %s""",
                                           [sec["subject_id"], sec["section_id"], week]).fetchall(),
                               columns=["student_key", "topic", "pct"])
        base = dict(section_id=sec["section_id"], subject_id=sec["subject_id"], subject_name=sec["subject_name"],
                    week=week)
        log_access(conn, user, request, section_id=sec["section_id"], student_key=student_key)
        if quizzes.empty:
            out.append(SectionStudy(**base, topics_available=False, weak_topics=[], strongest_topic=None,
                                    note="This subject's quizzes are not tagged with topics (or none are marked yet)."))
            continue
        results = study.topic_table(quizzes, student_key)
        weak = study.weak_topics(results)
        best = study.strongest_topic(results)
        out.append(SectionStudy(
            **base, topics_available=True, strongest_topic=best.topic if best else None,
            weak_topics=[WeakTopic(
                topic=w.topic, student_mean=w.student_mean, class_mean=w.class_mean, n_quizzes=w.n_quizzes,
                gap=w.gap, resources=[StudyResource(**r) for r in study.resources_for(sec["subject_id"], w.topic)])
                for w in weak],
            note="" if weak else f"No topic stands out yet (a topic needs at least {study.MIN_QUIZZES} quizzes)."))
    return StudentStudy(student_key=student_key, sections=out)
