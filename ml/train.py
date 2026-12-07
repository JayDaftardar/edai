"""Train, evaluate and save the risk classifier and mark regressor.

Splits (ml/terms.yaml) are by term: train on one cohort, tune + calibrate on a second (split by
student), report on a third, and check robustness on a fourth generated with shifted settings.

Usage:
    python -m ml.train                  # version = v<YYYYMMDD-HHMM>
    python -m ml.train --version v1
Writes ml/artifacts/<version>/ and docs/model_evaluation.md (+ figures in docs/model_evaluation/).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg

from config import ROOT, settings
from features.build_features import FEATURES
from ml import evaluate as ev
from ml.data import TRAIN_WEEKS, X, load_dataset, split_by_student
from ml.terms import load_terms
from ml.train_classifier import HIGH_SHARE, MEDIUM_SHARE, calibrate, calibrate_baseline, train_baseline, train_xgb
from ml.train_regressor import QUANTILES, train_regressor

ARTIFACTS = ROOT / "ml" / "artifacts"
MODEL_SPLITS = ("train", "validation", "test", "robustness")  # other terms (e.g. bias_proof) are monitoring-only
REPORT = ROOT / "docs" / "model_evaluation.md"
FIG_DIR = ROOT / "docs" / "model_evaluation"


def batch_ids(conn, terms: list[str]) -> dict[str, str]:
    rows = conn.execute("""
        SELECT DISTINCT ON (s.term) s.term, r.batch_id FROM audit.etl_runs r
        JOIN core.sections s ON r.batch_id LIKE s.term || '%%'
        WHERE r.status = 'succeeded' AND s.term = ANY(%s) ORDER BY s.term, r.finished_at DESC""", [terms])
    return dict(rows.fetchall())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=f"v{datetime.now():%Y%m%d-%H%M}")
    a = ap.parse_args(argv)
    t0 = time.time()
    terms = {split: cfg["term"] for split, cfg in load_terms().items() if split in MODEL_SPLITS}

    with psycopg.connect(settings.conninfo()) as conn:
        data = {split: load_dataset(conn, [term]) for split, term in terms.items()}
        batches = batch_ids(conn, list(terms.values()))
    for split, df in data.items():
        if df.empty:
            raise SystemExit(f"no feature rows for {split} term {terms[split]}; run `python tasks.py setup-terms`")
    tune, cal = split_by_student(data["validation"])
    train, test, robust = data["train"], data["test"], data["robustness"]
    print(f"rows: train {len(train):,} | tune {len(tune):,} | calibrate {len(cal):,} | test {len(test):,} "
          f"| robustness {len(robust):,}")

    print("baseline: logistic regression")
    baseline = train_baseline(train)
    base_iso = calibrate_baseline(baseline, cal)
    print("XGBoost grid (early stopping on tuning half):")
    xgb, params, grid = train_xgb(train, tune)
    risk = calibrate(xgb, params, cal)
    print(f"bands: High >= {risk.high_threshold:.3f}, Medium >= {risk.medium_threshold:.3f}")
    print("mark regressor (quantiles 10/50/90)")
    marks = train_regressor(train, tune)

    # --- evaluation -------------------------------------------------------------
    results = {}
    for name, df in [("test", test), ("robustness", robust)]:
        p_x = risk.prob(df)
        p_l = base_iso.predict(baseline.predict_proba(X(df))[:, 1])
        band = risk.band(p_x)
        results[name] = {
            "xgboost": ev.overall(df, p_x), "logistic": ev.overall(df, p_l),
            "xgboost_by_week": ev.by_week(df, p_x), "logistic_by_week": ev.by_week(df, p_l),
            "by_cause": ev.by_cause(df, band), "brief_example": ev.brief_example(df, band),
            "marks": ev.mark_metrics(df, marks.predict(df)),
            "band_share": pd.Series(band).value_counts(normalize=True).round(3).to_dict(),
            "_probs": {"XGBoost (calibrated)": p_x, "Logistic (calibrated)": p_l},
        }
    figs = ev.figures(test, results["test"]["_probs"],
                      {"XGBoost": results["test"]["xgboost_by_week"],
                       "Logistic": results["test"]["logistic_by_week"]}, FIG_DIR)
    figs["importance"] = ev.importance_figure(xgb, FEATURES, FIG_DIR)

    # --- save ---------------------------------------------------------------------
    out = ARTIFACTS / a.version
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(risk, out / "classifier.joblib")
    joblib.dump({"model": baseline, "calibrator": base_iso}, out / "baseline.joblib")
    joblib.dump(marks, out / "regressor.joblib")
    summary = {split: {k: (v if not isinstance(v, pd.DataFrame) else v.reset_index().to_dict("records"))
                       for k, v in r.items() if not k.startswith("_")} for split, r in results.items()}
    meta = {
        "version": a.version, "created_at": datetime.now().isoformat(timespec="seconds"),
        "features": FEATURES, "train_weeks": TRAIN_WEEKS, "terms": terms, "data_batches": batches,
        "classifier": {"params": params, "grid": grid, "high_threshold": risk.high_threshold,
                       "medium_threshold": risk.medium_threshold, "high_share": HIGH_SHARE,
                       "medium_share": MEDIUM_SHARE},
        "regressor": {"quantiles": QUANTILES},
        "metrics": summary,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=_json) + "\n")
    (ARTIFACTS / "LATEST").write_text(a.version + "\n")
    REPORT.write_text(render(meta, results, figs), encoding="utf-8")

    t = results["test"]
    print(f"\nTEST {terms['test']}: XGBoost PR-AUC {t['xgboost']['pr_auc']:.3f} vs logistic "
          f"{t['logistic']['pr_auc']:.3f}; Brier {t['xgboost']['brier']:.3f}; ECE {t['xgboost']['ece']:.3f}")
    w6 = t["xgboost_by_week"].loc[6]
    print(f"week 6: PR-AUC {w6['pr_auc']:.3f}, recall@top10% {w6['recall_top10']:.3f}, "
          f"recall@top25% {w6['recall_top25']:.3f}")
    print(f"brief example flagged in week 7 (before midterm): {t['brief_example']['flagged_week7']:.1%}")
    print(f"saved {out} and {REPORT} in {time.time() - t0:.0f}s")


def _json(o):
    if isinstance(o, np.integer | np.floating):
        return o.item()
    if isinstance(o, pd.Series):
        return o.to_dict()
    raise TypeError(type(o))


def render(meta: dict, results: dict, figs: dict) -> str:
    t, r = results["test"], results["robustness"]
    terms = meta["terms"]
    rel = lambda p: Path(p).relative_to(REPORT.parent).as_posix()  # noqa: E731

    def overall_table(res):
        rows = pd.DataFrame({"XGBoost": res["xgboost"], "Logistic": res["logistic"]}).T
        rows.index.name = "model"
        return ev.fmt_table(rows[["pr_auc", "roc_auc", "brier", "ece", "recall_top10", "precision_top10",
                                  "recall_top25", "precision_top25"]])

    wk = t["xgboost_by_week"].loc[ev.REPORT_WEEKS].join(
        t["logistic_by_week"].loc[ev.REPORT_WEEKS][["pr_auc"]].rename(columns={"pr_auc": "pr_auc_logistic"}))
    m = t["marks"]
    be = t["brief_example"]
    clf = meta["classifier"]
    return f"""# Model evaluation: {meta['version']}

Generated by `python -m ml.train` on {meta['created_at']}. Artifacts: `ml/artifacts/{meta['version']}/`.

## Setup

| Split | Term | Use |
|---|---|---|
| train | {terms['train']} | fit models (weeks 1-15) |
| validation | {terms['validation']} | half the students: grid search + early stopping; other half: calibration, bands |
| test | {terms['test']} | all results below unless noted |
| robustness | {terms['robustness']} | more shocks and disengagement, more background shocks, 1.4x noise |

Each row is one student × subject × week (weeks 1-15; week 16 holds the final exam). {len(meta['features'])} features
from `features.weekly_snapshot`, no demographics. Selected XGBoost: `{clf['params']}`.
Support bands, from the calibration half: **High** ≥ {clf['high_threshold']:.3f} (≈ top {clf['high_share']:.0%}),
**Medium** ≥ {clf['medium_threshold']:.3f} (next {clf['medium_share']:.0%}).
Test band shares: {t['band_share']}.

## Overall (test term)

Base rate (Fail or Withdrawn): {t['xgboost']['base_rate']:.3f}. Recall@top-k flags the top k% of enrolments
in each week (teacher capacity), averaged over weeks. With a 24% base rate, recall@top10% cannot exceed ≈ 0.42.

{overall_table(t)}

![PR and calibration]({rel(figs['pr_calibration'])})

## How early? (test term, XGBoost)

{ev.fmt_table(wk)}

![By week]({rel(figs['by_week'])})

## Detection by hidden cause (test term)

Share of at-risk enrolments flagged High or Medium, by the synthetic answer key's primary cause.

{ev.fmt_table(t['by_cause'])}

**Brief example** (at-risk, time-management cause: good attendance, falling quiz scores, late submissions;
{be['enrolments']} enrolments): **{be['flagged_week7']:.1%} flagged High/Medium in week 7**, the last snapshot before
the week-{ev.MIDTERM_WEEK} midterm ({be['flagged_weeks_6_and_7']:.1%} in both weeks 6 and 7). For comparison,
{be['false_alarm_rate_week7']:.1%} of enrolments that do *not* end at risk are flagged in week 7. Flagged in at least
one of weeks 1-7: {be['flagged_any_week_before_midterm']:.1%} (generous, because early weeks have more false alarms).

## Projected final mark (test term, completed enrolments)

Median-quantile MAE {m['mae']:.1f} marks; 80% interval coverage {m['coverage_80']:.1%} (target 80%).
MAE by week: {m['mae_by_week']}. Coverage by week: {m['coverage_by_week']}.

## Robustness term ({terms['robustness']}, shifted settings)

{overall_table(r)}

Brief example flagged in week 7: {r['brief_example']['flagged_week7']:.1%}.
Mark MAE {r['marks']['mae']:.1f}, interval coverage {r['marks']['coverage_80']:.1%}.

## Feature importance

![Importance]({rel(figs['importance'])})
"""


if __name__ == "__main__":
    main()
