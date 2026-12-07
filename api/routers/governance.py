"""Responsible-use oversight for admins: fairness monitoring results and the student-data access log."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from psycopg import Connection

from api.auth import User, require_role
from api.db import get_conn
from api.schemas import (
    AccessDay,
    AccessEntry,
    AccessLog,
    AccessSummaryRow,
    FairnessAlert,
    FairnessGroup,
    FairnessLatest,
    FairnessRunOut,
    ProxyValue,
)

router = APIRouter(tags=["governance"])
admin = require_role("admin")


@router.get("/fairness/latest", response_model=FairnessLatest,
            summary="Newest fairness run per model version, term and scenario (admin)")
def fairness_latest(term: str | None = Query(None, description="Only this term"),
                    scenario: str | None = Query(None, description="Only this scenario, e.g. monitor or bias-on"),
                    _: User = Depends(admin), conn: Connection = Depends(get_conn)):
    heads = conn.execute("""
        SELECT DISTINCT ON (model_version, term, scenario) run_id, model_version, term, scenario, weeks, created_at
        FROM ml.fairness_runs WHERE (%(term)s::text IS NULL OR term = %(term)s)
          AND (%(scenario)s::text IS NULL OR scenario = %(scenario)s)
        ORDER BY model_version, term, scenario, created_at DESC""", {"term": term, "scenario": scenario}).fetchall()
    ids = [h["run_id"] for h in heads]
    rows = conn.execute("""SELECT run_id, group_attr, "group", metric, value, n FROM ml.fairness_runs
                           WHERE run_id = ANY(%s) ORDER BY run_id, group_attr, "group", metric""", [ids]).fetchall()
    alerts = conn.execute("SELECT run_id, group_attr, metric, gap, threshold, detail FROM ml.fairness_alerts"
                          " WHERE run_id = ANY(%s) ORDER BY group_attr, metric", [ids]).fetchall()
    proxy = conn.execute("SELECT run_id, group_attr, feature, metric, value FROM ml.proxy_audit"
                         " WHERE run_id = ANY(%s) AND (metric = 'joint_auc' OR metric = 'smd')", [ids]).fetchall()

    runs = []
    for h in sorted(heads, key=lambda r: (r["term"], r["scenario"], r["model_version"])):
        groups: dict[tuple[str, str], FairnessGroup] = {}
        for r in (r for r in rows if r["run_id"] == h["run_id"]):
            g = groups.setdefault((r["group_attr"], r["group"]), FairnessGroup(
                group_attr=r["group_attr"], group=r["group"], n_rows=r["n"], metrics={}))
            g.metrics[r["metric"]] = r["value"]
        runs.append(FairnessRunOut(
            **h, groups=list(groups.values()),
            alerts=[FairnessAlert(**{k: a[k] for k in ("group_attr", "metric", "gap", "threshold", "detail")})
                    for a in alerts if a["run_id"] == h["run_id"]],
            proxy=[ProxyValue(**{k: p[k] for k in ("group_attr", "feature", "metric", "value")})
                   for p in proxy if p["run_id"] == h["run_id"]]))
    return FairnessLatest(runs=runs)


@router.get("/audit/access", response_model=AccessLog, summary="Who read which student data, and when (admin)")
def access_log(days: int = Query(30, ge=1, le=365, description="Look back this many days"),
               user_id: str | None = Query(None, description="Only this user"),
               student_key: str | None = Query(None, description="Only reads of this student"),
               limit: int = Query(200, ge=1, le=1000),
               _: User = Depends(admin), conn: Connection = Depends(get_conn)):
    where = """l.at >= now() - make_interval(days => %(days)s) AND (%(user)s::text IS NULL OR l.user_id = %(user)s)
               AND (%(student)s::text IS NULL OR l.student_key = %(student)s)"""
    p = {"days": days, "user": user_id, "student": student_key, "limit": limit}
    summary = conn.execute(f"""
        SELECT l.user_id, t.name, l.role, count(*) AS reads, count(DISTINCT l.student_key) AS students,
               count(DISTINCT l.section_id) AS sections, max(l.at) AS last_at
        FROM audit.access_log l LEFT JOIN core.teachers t ON t.teacher_id = l.user_id
        WHERE {where} GROUP BY l.user_id, t.name, l.role ORDER BY reads DESC""", p).fetchall()
    by_day = conn.execute(f"""SELECT (l.at AT TIME ZONE 'UTC')::date AS day, count(*) AS reads
                              FROM audit.access_log l WHERE {where} GROUP BY 1 ORDER BY 1""", p).fetchall()
    entries = conn.execute(f"""
        SELECT l.log_id, l.at, l.user_id, l.role, l.method, l.path, l.section_id, l.student_key, l.n_students,
               l.status FROM audit.access_log l WHERE {where} ORDER BY l.at DESC, l.log_id DESC LIMIT %(limit)s""",
                           p).fetchall()
    return AccessLog(days=days, summary=[AccessSummaryRow(**s) for s in summary],
                     by_day=[AccessDay(**d) for d in by_day], entries=[AccessEntry(**e) for e in entries])
