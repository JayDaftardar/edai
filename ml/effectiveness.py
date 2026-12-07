"""Intervention effectiveness: do students who received an action do better than similar students who did not?

Design (risk-set matching). At each week in which actions were logged, every enrolment not yet acted on is in the
*risk set*. Students who received action A that week are matched, one to one, to students in the same risk set
who did not, using a propensity score fitted on the weekly features the dashboard shows (marks, attendance,
lateness, activity, ...). Outcomes are then compared within matched pairs, with a student-level bootstrap interval:

* final_mark      final mark (withdrawn students have none)
* at_risk_pct     percentage points of students who end Fail or Withdrawn
* risk_change     change in the model's probability from the action week to 4 weeks later

This is **associational, not causal**. Matching adjusts only for what is measured. A teacher also sees things the
data does not (and chooses who to help for reasons we cannot observe), so unmeasured differences can remain. On
the synthetic term the planted effects are known exactly (ml.intervention_truth), so the report also shows how
close the matched estimate gets, and how misleading the naive comparison is.

Usage:
    python -m ml.effectiveness --term 2032-T1       # estimate, store in ml.intervention_effects, write the report
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import psycopg
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import ROOT, settings
from features.build_features import FEATURES, query_df

OUTCOMES = {"final_mark": "Final mark (points)", "at_risk_pct": "Fail or Withdraw (percentage points)",
            "risk_change": "Change in model probability over 4 weeks (points)"}
CALIPER_SD = 0.2          # match only within 0.2 standard deviations of the propensity logit
MIN_PAIRS = 20            # fewer matched pairs than this: estimate not reported
FOLLOW_UP_WEEKS = 4
BOOT = 500
PROFILES = ["Content struggle", "Time management", "Disengaging", "Sudden drop"]
CAVEAT = ("Associational, not causal: students who received an action are compared with similar students who did "
          "not, matched on the measures shown in the dashboard. Differences the data cannot see may remain.")


@dataclass
class Frame:
    """Risk-set rows: one per (enrolment, action week) while the enrolment had not yet been acted on."""

    rows: pd.DataFrame            # features + treated, action, week, outcomes, profile
    weeks: list[int]
    prob: pd.DataFrame            # model probability by student, section and week (for trajectories)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_frame(conn, term: str, version: str) -> Frame:
    first = query_df(conn, """
        SELECT DISTINCT ON (i.student_key, i.section_id) i.student_key, i.section_id, i.week AS act_week, i.action
        FROM ml.interventions i JOIN core.sections s USING (section_id)
        WHERE s.term = %s ORDER BY i.student_key, i.section_id, i.week, i.intervention_id""", [term])
    if first.empty:
        raise SystemExit(f"no interventions logged for {term}")
    weeks = sorted(first["act_week"].unique().astype(int))
    feats = query_df(conn, "SELECT * FROM features.weekly_snapshot WHERE term = %s AND week = ANY(%s)", [term, weeks])
    feats[FEATURES] = feats[FEATURES].astype(float)
    labels = query_df(conn, "SELECT student_key, section_id, final_mark::float8 AS final_mark, at_risk FROM"
                            " features.labels WHERE term = %s", [term])
    prob = query_df(conn, """
        SELECT p.student_key, p.section_id, p.week, p.prob::float8 AS prob, pr.profile FROM ml.predictions p
        LEFT JOIN ml.profiles pr USING (prediction_id) WHERE p.term = %s AND p.model_version = %s""", [term, version])
    rows = feats.merge(first, on=["student_key", "section_id"], how="left").merge(
        labels, on=["student_key", "section_id"], how="left")
    rows = rows[rows["act_week"].isna() | (rows["week"] <= rows["act_week"])]          # not yet acted on at `week`
    rows["treated"] = rows["act_week"].eq(rows["week"])
    rows["action"] = np.where(rows["treated"], rows["action"], None)
    rows["at_risk_pct"] = rows["at_risk"].astype(float) * 100
    now = prob.rename(columns={"prob": "prob_now"})
    later = prob[["student_key", "section_id", "week", "prob"]].assign(week=lambda d: d["week"] - FOLLOW_UP_WEEKS)
    rows = rows.merge(now, on=["student_key", "section_id", "week"], how="left").merge(
        later.rename(columns={"prob": "prob_later"}), on=["student_key", "section_id", "week"], how="left")
    rows["risk_change"] = (rows["prob_later"] - rows["prob_now"]) * 100
    rows["profile"] = rows["profile"].fillna("Not flagged")
    return Frame(rows.reset_index(drop=True), weeks, prob[["student_key", "section_id", "week", "prob"]])


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def propensity_logit(rows: pd.DataFrame, treated: np.ndarray) -> np.ndarray:
    """Logit of P(acted on this week | features, week) from a regularised logistic regression."""
    X = pd.concat([rows[FEATURES], pd.get_dummies(rows["week"], prefix="w", dtype=float)], axis=1)
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LogisticRegression(C=0.5, max_iter=2000))
    p = np.clip(model.fit(X, treated).predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def match(rows: pd.DataFrame, treated_mask: np.ndarray, control_mask: np.ndarray, logit: np.ndarray) -> pd.DataFrame:
    """One-to-one nearest-neighbour matching on the propensity logit, within the same week, without replacement,
    inside a caliper. Returns (treated_row, control_row) index pairs."""
    caliper = CALIPER_SD * np.std(logit[treated_mask | control_mask])
    pairs = []
    for week in rows["week"].unique():
        in_week = (rows["week"] == week).to_numpy()
        t_idx = np.where(treated_mask & in_week)[0]
        c_idx = np.where(control_mask & in_week)[0]
        if not len(t_idx) or not len(c_idx):
            continue
        used = np.zeros(len(c_idx), bool)
        for ti in t_idx[np.argsort(-logit[t_idx])]:        # hardest-to-match (highest propensity) first
            dist = np.where(used, np.inf, np.abs(logit[c_idx] - logit[ti]))
            j = int(np.argmin(dist))
            if dist[j] <= caliper:
                used[j] = True
                pairs.append((ti, c_idx[j]))
    return pd.DataFrame(pairs, columns=["t", "c"])


def estimate(rows: pd.DataFrame, pairs: pd.DataFrame, outcome: str, seed: int = 0) -> dict:
    """Mean treated-minus-matched difference with a bootstrap interval over pairs."""
    v = rows[outcome].to_numpy(float)
    d = v[pairs["t"].to_numpy()] - v[pairs["c"].to_numpy()]
    d = d[~np.isnan(d)]
    if len(d) < MIN_PAIRS:
        return {"n_pairs": len(d), "estimate": None, "ci_low": None, "ci_high": None}
    boot = np.random.default_rng(seed).choice(d, (BOOT, len(d))).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n_pairs": len(d), "estimate": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def naive(rows: pd.DataFrame, treated_mask: np.ndarray, control_mask: np.ndarray, outcome: str) -> float | None:
    t, c = rows.loc[treated_mask, outcome].mean(), rows.loc[control_mask, outcome].mean()
    return None if np.isnan(t) or np.isnan(c) else float(t - c)


def regression_adjusted(d: dict, seed: int = 0) -> dict:
    """Robustness check: model the final mark from the features using controls only, then average how far
    acted-on students fall from that prediction. Returns the estimate, a bootstrap interval and each student's
    residual (for diagnostics)."""
    sub, treated = d["sub"], d["treated"]
    ok = sub["final_mark"].notna().to_numpy()
    ctrl, trt = (~treated) & ok, treated & ok
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed).fit(
        sub.loc[ctrl, FEATURES], sub.loc[ctrl, "final_mark"])
    resid = sub.loc[trt, "final_mark"] - model.predict(sub.loc[trt, FEATURES])
    boot = np.random.default_rng(seed).choice(resid.to_numpy(), (BOOT, len(resid))).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"estimate": float(resid.mean()), "ci_low": float(lo), "ci_high": float(hi), "n_pairs": len(resid),
            "resid": sub.loc[trt, ["student_key", "section_id"]].assign(resid=resid.to_numpy())}


def balance(rows: pd.DataFrame, pairs: pd.DataFrame, treated_mask: np.ndarray, control_mask: np.ndarray,
            features: list[str]) -> pd.DataFrame:
    """Standardised mean difference of features before and after matching (|SMD| < 0.1 is well balanced)."""
    def smd(a, b):
        pooled = np.sqrt((np.nanvar(a) + np.nanvar(b)) / 2)
        return np.nan if pooled == 0 else (np.nanmean(a) - np.nanmean(b)) / pooled

    out = []
    for f in features:
        v = rows[f].to_numpy(float)
        out.append({"feature": f, "before": smd(v[treated_mask], v[control_mask]),
                    "after": smd(v[pairs["t"].to_numpy()], v[pairs["c"].to_numpy()])})
    return pd.DataFrame(out).set_index("feature")


def analyse(frame: Frame, seed: int = 0, controls: str = "risk_set") -> tuple[pd.DataFrame, dict]:
    """Effects for every action (and 'any'), overall and by behaviour profile. Returns (results, diagnostics).

    controls: "risk_set" (default) compares with everyone not yet acted on that week, including students who are
    acted on later (this dilutes effects slightly); "never" uses only students never acted on (this tends to pick
    students who stayed well, flattering the controls).
    """
    rows = frame.rows
    results, diag = [], {}
    for action in [*sorted(rows.loc[rows["treated"], "action"].dropna().unique()), "any"]:
        treated_mask = (rows["treated"] & ((rows["action"] == action) if action != "any" else True)).to_numpy()
        control_mask = (~rows["treated"]).to_numpy()
        if controls == "never":
            control_mask = control_mask & rows["act_week"].isna().to_numpy()
        sel = treated_mask | control_mask
        sub = rows[sel].reset_index(drop=True)
        t_m, c_m = treated_mask[sel], control_mask[sel]
        logit = propensity_logit(sub, t_m.astype(int))
        pairs = match(sub, t_m, c_m, logit)
        diag[action] = {"n_treated": int(t_m.sum()), "n_matched": len(pairs),
                        "balance": balance(sub, pairs, t_m, c_m, FEATURES), "logit": logit, "treated": t_m,
                        "pairs": pairs, "sub": sub}
        for profile in ["All", *PROFILES, "Not flagged"]:
            keep = pairs if profile == "All" else pairs[sub.loc[pairs["t"], "profile"].to_numpy() == profile]
            n_t = int(t_m.sum() if profile == "All" else (t_m & (sub["profile"] == profile).to_numpy()).sum())
            for outcome in OUTCOMES:
                est = estimate(sub, keep, outcome, seed) if len(keep) else {"n_pairs": 0, "estimate": None,
                                                                            "ci_low": None, "ci_high": None}
                nv = naive(sub, t_m if profile == "All" else t_m & (sub["profile"] == profile).to_numpy(),
                           c_m, outcome)
                results.append({"action": action, "profile": profile, "outcome": outcome, "n_treated": n_t, **est,
                                "naive": nv})
    return pd.DataFrame(results), diag


# ---------------------------------------------------------------------------
# Storage and ground truth
# ---------------------------------------------------------------------------


def write_results(conn, term: str, version: str, results: pd.DataFrame) -> str:
    from etl.load_synthetic import copy_frame

    run_id = f"{term}@{datetime.now(UTC):%Y%m%dT%H%M%S}"
    conn.execute("DELETE FROM ml.intervention_effects WHERE term = %s AND model_version = %s", [term, version])
    out = results.drop(columns="naive").assign(run_id=run_id, term=term, model_version=version)
    out = out[out["estimate"].notna()]
    copy_frame(conn, "ml.intervention_effects", out[
        ["run_id", "term", "model_version", "action", "profile", "outcome", "n_treated", "n_pairs", "estimate",
         "ci_low", "ci_high"]])
    return run_id


def planted_truth(conn, term: str) -> pd.DataFrame:
    """Expected true effect of each logged action (synthetic answer key; evaluation only)."""
    t = query_df(conn, """
        SELECT t.student_key, t.section_id, t.action, t.hidden_cause, t.true_effect_mark::float8 AS mark,
               t.true_effect_atrisk::float8 AS atrisk
        FROM ml.intervention_truth t JOIN core.sections s USING (section_id) WHERE s.term = %s""", [term])
    t["atrisk"] *= 100
    return t


def main(argv=None) -> None:
    from ml.effectiveness_report import render
    from ml.predict import latest_version

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--term")
    ap.add_argument("--version")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    version = a.version or latest_version()
    with psycopg.connect(settings.conninfo()) as conn:
        term = a.term or conn.execute("SELECT s.term FROM ml.interventions i JOIN core.sections s USING (section_id)"
                                      " WHERE i.simulated GROUP BY 1 ORDER BY max(i.created_at) DESC LIMIT 1"
                                      ).fetchone()[0]
        frame = load_frame(conn, term, version)
        results, diag = analyse(frame)
        sensitivity, _ = analyse(frame, controls="never")
        truth = planted_truth(conn, term)
        run_id = None if a.no_write else write_results(conn, term, version, results)
        conn.commit()
    (ROOT / "docs").joinpath("intervention_effectiveness.md").write_text(
        render(term, version, run_id, frame, results, diag, truth, sensitivity), encoding="utf-8")
    top = results[(results["profile"] == "All") & (results["outcome"] == "final_mark")]
    cols = ["action", "n_treated", "n_pairs", "naive", "estimate", "ci_low", "ci_high"]
    print(top[cols].round(2).to_string(index=False))
    print("wrote docs/intervention_effectiveness.md" + (f"; stored run {run_id}" if run_id else ""))


if __name__ == "__main__":
    main()
