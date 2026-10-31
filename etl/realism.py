"""Realism checks for a synthetic run, computed on the clean tables from `generate()`."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KEY = ["student_id", "section_id"]

# name -> (low, high); None = unbounded
TARGETS = {
    "fail_or_withdraw_rate": (0.20, 0.25),
    "attendance_final_corr": (0.40, 0.50),
    "naive_auc_week16": (None, 0.95),
    "brief_example_count": (20, None),
}


def enrolment_summary(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Whole-term aggregates per student x section (deliberately naive: no timing information)."""
    att = t["attendance"].groupby(KEY)["present"].mean().rename("attendance_rate")

    q = t["assessments"][t["assessments"]["type"] == "quiz"]
    q = q.assign(pct=q["score"] / q["max_score"])
    quiz = q.groupby(KEY).agg(quiz_mean=("pct", "mean"), quizzes_taken=("pct", "size"))
    early = q[q["week"] <= 5].groupby(KEY)["pct"].mean().rename("quiz_early")
    late_q = q[q["week"] >= 10].groupby(KEY)["pct"].mean().rename("quiz_late")

    sub = t["submissions"]
    subs = sub.groupby(KEY).agg(
        completion=("status", lambda x: (x != "missing").mean()),
        n_late=("status", lambda x: (x == "late").sum()),
    )
    act = t["activity"].groupby(KEY)["clicks"].sum().rename("clicks_total")

    df = (t["enrolments"].set_index(KEY)
          .join([att, quiz, early, late_q, subs, act])
          .join(t["outcomes"].set_index(KEY))
          .join(t["synthetic_truth"].set_index(KEY)[["archetype", "primary_cause", "withdraw_week"]]))
    weeks_active = df["withdraw_week"].fillna(16)
    df["clicks_per_week"] = df["clicks_total"].fillna(0) / weeks_active
    df["quiz_change"] = df["quiz_late"] - df["quiz_early"]
    df["at_risk"] = df["result"].isin(["Fail", "Withdrawn"])
    return df.reset_index()


def naive_auc(df: pd.DataFrame, seed: int = 0) -> float:
    """5-fold CV AUC of a logistic model on whole-term averages (excludes exams)."""
    cols = ["attendance_rate", "quiz_mean", "completion", "n_late", "clicks_per_week"]
    X = df[cols].fillna(0).to_numpy()
    X[:, -1] = np.log1p(X[:, -1])
    y = df["at_risk"].to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, prob))


def brief_example(df: pd.DataFrame) -> pd.DataFrame:
    """The brief's scenario: reasonable attendance, falling quiz scores, repeated late submissions."""
    return df[(df["attendance_rate"] >= 0.80) & (df["quiz_change"] <= -0.10) & (df["n_late"] >= 2)]


def compute_metrics(t: dict[str, pd.DataFrame]) -> dict:
    df = enrolment_summary(t)
    completed = df[df["result"] != "Withdrawn"]
    ex = brief_example(df)
    demo = t["demographics"].set_index("student_id")["commuter"]
    att_by_commuter = df.join(demo, on="student_id").groupby("commuter")["attendance_rate"].mean()

    return {
        "enrolments": len(df),
        "students": int(df["student_id"].nunique()),
        "outcome_mix": df["result"].value_counts(normalize=True).round(4).to_dict(),
        "fail_or_withdraw_rate": float(df["at_risk"].mean()),
        "archetype_share": (t["synthetic_truth"].drop_duplicates("student_id")["archetype"]
                            .value_counts(normalize=True).round(4).to_dict()),
        "attendance_final_corr": float(completed["attendance_rate"].corr(completed["final_mark"])),
        "quiz_final_corr": float(completed["quiz_mean"].corr(completed["final_mark"])),
        "completion_final_corr": float(completed["completion"].corr(completed["final_mark"])),
        "clicks_final_corr": float(np.log1p(completed["clicks_per_week"]).corr(completed["final_mark"])),
        "naive_auc_week16": naive_auc(df),
        "brief_example_count": len(ex),
        "brief_example_at_risk_rate": float(ex["at_risk"].mean()) if len(ex) else float("nan"),
        "brief_example_archetypes": ex["archetype"].value_counts().to_dict(),
        "commuter_attendance_gap": float(att_by_commuter.get(True, np.nan)
                                         - att_by_commuter.get(False, np.nan)),
        "risk_rate_by_archetype": df.groupby("archetype")["at_risk"].mean().round(3).to_dict(),
    }


def check(metrics: dict) -> list[tuple[str, float, str, bool]]:
    rows = []
    for name, (lo, hi) in TARGETS.items():
        v = metrics[name]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        band = f"[{'-inf' if lo is None else lo}, {'inf' if hi is None else hi}]"
        rows.append((name, float(v), band, ok))
    return rows
