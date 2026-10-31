"""Health, current user, and model health."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, Request
from psycopg import Connection

from api.auth import User, current_user, require_role
from api.db import current_model_version, get_conn
from api.schemas import Health, Me, ModelHealth, Term
from config import ROOT

router = APIRouter(tags=["system"])


@router.get("/health", response_model=Health, summary="Liveness (no auth)")
def health(request: Request):
    try:
        with request.app.state.pool.connection(timeout=2) as conn:
            version = current_model_version(conn)
        return Health(status="ok", database=True, model_version=version)
    except Exception:
        return Health(status="degraded", database=False, model_version=None)


@router.get("/me", response_model=Me, summary="The authenticated user")
def me(user: User = Depends(current_user)):
    return Me(user_id=user.user_id, name=user.name, role=user.role)


@router.get("/terms", response_model=list[Term], summary="Terms, newest first")
def terms(_: User = Depends(current_user), conn: Connection = Depends(get_conn)):
    return conn.execute("""
        SELECT t.term, t.start_date::text AS start_date, t.weeks,
               (SELECT max(p.week) FROM ml.predictions p WHERE p.term = t.term AND p.model_version = %s) AS latest_week
        FROM core.terms t ORDER BY t.start_date DESC""", [current_model_version(conn)]).fetchall()


@router.get("/model/health", response_model=ModelHealth, summary="Model version, test metrics, coverage (admin)")
def model_health(_: User = Depends(require_role("admin")), conn: Connection = Depends(get_conn)):
    version = current_model_version(conn)
    meta_file = ROOT / "ml" / "artifacts" / str(version) / "metadata.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    test = meta.get("metrics", {}).get("test", {})
    metrics = None
    if test:
        x = test["xgboost"]
        metrics = {k: round(x[k], 4) for k in ["pr_auc", "roc_auc", "brier", "ece", "recall_top10", "recall_top25"]}
        metrics["brief_example_flagged_week7"] = round(test["brief_example"]["flagged_week7"], 4)
        metrics["mark_mae"] = round(test["marks"]["mae"], 2)
    counts: dict[str, dict[str, int]] = {}
    for r in conn.execute("SELECT term, band, count(*) AS n FROM ml.predictions WHERE model_version = %s"
                          " GROUP BY 1, 2 ORDER BY 1, 2", [version]):
        counts.setdefault(r["term"], {})[r["band"]] = r["n"]
    n_expl = conn.execute("SELECT count(*) AS n FROM ml.explanations e JOIN ml.predictions p USING (prediction_id)"
                          " WHERE p.model_version = %s", [version]).fetchone()["n"]
    fb = conn.execute("""
        SELECT count(*) AS n, count(*) FILTER (WHERE verdict IN ('agree', 'already_aware')) AS yes,
               count(*) FILTER (WHERE verdict = 'disagree') AS no
        FROM ml.feedback WHERE model_version = %s""", [version]).fetchone()
    judged = fb["yes"] + fb["no"]
    return ModelHealth(model_version=version, trained_at=meta.get("created_at"), test_metrics=metrics,
                       predictions_by_term=counts, explanations=n_expl,
                       feedback_agreement=fb["yes"] / judged if judged else None, feedback_count=fb["n"])
