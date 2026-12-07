"""Bias monitoring: do predictions treat groups of students differently, and could a model input be standing in
for a protected attribute?

Two layers, run together on a model's predictions for a term:

1. Outcome audit (Fairlearn MetricFrame) by gender, age band, disability, deprivation band and commuter status:
   flag rate, recall (1 - miss rate), false-positive rate, precision, and calibration (mean predicted vs
   observed). Gaps between groups are compared with alert thresholds, and each group is also compared with
   everyone else with a student-level bootstrap interval, so noise is visible.
2. Proxy audit on the model's inputs: per feature, how strongly it differs between groups (standardised mean
   difference), mutual information, and whether the inputs together can predict the attribute (joint AUC).
   A feature that predicts group membership can leak group differences into predictions even though no
   demographic is ever a model input.

Only this module (and ml/mitigate.py) reads `restricted.demographics`, through the audit database role.
Results are aggregates and are written to ml.fairness_runs / ml.fairness_alerts / ml.proxy_audit.

Usage:
    python -m ml.fairness run                      # latest model, every term with predictions
    python -m ml.fairness run --terms 2028-T1
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, false_positive_rate, selection_rate, true_positive_rate
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder

from features.build_features import FEATURES, query_df

FAMILY_Z = 3.29               # two-sided 0.001: Bonferroni for ~45 group comparisons per run

GROUP_ATTRS = {"gender": "Gender", "age_band": "Age band", "disability": "Disability",
               "deprivation_band": "Deprivation band", "commuter": "Commuter"}
EVAL_WEEKS = (6, 8, 10)        # weeks pooled for outcome metrics (before and after the midterm)
PROXY_WEEK = 8                 # one row per enrolment for the proxy audit (no repeated weeks)
MIN_SUPPORT = 400              # enrolments a group needs before it can raise an alert (smaller groups are too noisy)

# Fixed in advance and validated on the unbiased terms (docs/fairness.md); not tuned on the biased term.
# Gap metrics fire when the group-vs-rest gap is at least the tolerance AND its family-wise interval excludes 0.
THRESHOLDS = {
    "flag_rate_gap": 0.05,     # group flagged this much more/less often than everyone else
    "recall_gap": 0.10,        # group's students who need support are found this much more/less often
    "fpr_gap": 0.05,           # students who do not need support are flagged this much more/less often
    "calibration_gap": 0.05,   # group's (mean predicted - observed) differs from the overall by this much
    "proxy_smd": 0.30,         # a feature differing between groups by 0.3 pooled standard deviations
    "proxy_joint_auc": 0.60,   # model inputs predict group membership clearly better than chance
}
STORED_METRICS = ["n", "n_enrol", "n_pos_enrol", "flag_rate", "recall", "miss_rate", "fpr", "precision",
                  "mean_pred", "observed_rate", "calibration_gap", "calibration_gap_vs_overall",
                  "flag_gap_vs_rest", "flag_gap_lo", "flag_gap_hi",
                  "recall_gap_vs_rest", "recall_gap_lo", "recall_gap_hi",
                  "fpr_gap_vs_rest", "fpr_gap_lo", "fpr_gap_hi"]


@dataclass
class Run:
    run_id: str
    model_version: str
    term: str
    scenario: str
    weeks: tuple[int, ...]
    groups: pd.DataFrame          # one row per attribute x group, STORED_METRICS columns
    alerts: pd.DataFrame          # group_attr, metric, gap, threshold, detail
    proxy: pd.DataFrame           # group_attr, feature, metric, value
    features: list[str] = field(default_factory=lambda: list(FEATURES))


# ---------------------------------------------------------------------------
# Data (through the audit role)
# ---------------------------------------------------------------------------


def fetch_demographics(conn) -> pd.DataFrame:
    """student_key plus readable group labels for each protected attribute."""
    d = query_df(conn, "SELECT student_key, gender, age_band, disability, deprivation_band, commuter"
                       " FROM restricted.demographics")
    yes_no = {True: "Yes", False: "No"}
    d["disability"] = d["disability"].map(yes_no)
    d["commuter"] = d["commuter"].map(yes_no)
    d["deprivation_band"] = d["deprivation_band"].map(lambda b: f"Band {int(b)}" if pd.notna(b) else None)
    return d


def prediction_frame(conn, term: str, version: str, weeks=EVAL_WEEKS) -> pd.DataFrame:
    d = query_df(conn, """
        SELECT p.student_key, p.section_id, p.week, p.prob, p.band, l.at_risk
        FROM ml.predictions p JOIN features.labels l USING (student_key, section_id)
        WHERE p.term = %s AND p.model_version = %s AND p.week = ANY(%s)""", [term, version, list(weeks)])
    d["prob"] = d["prob"].astype(float)
    d["at_risk"] = d["at_risk"].astype(bool)
    return d


def feature_frame(conn, term: str, week: int = PROXY_WEEK) -> pd.DataFrame:
    d = query_df(conn, "SELECT * FROM features.weekly_snapshot WHERE term = %s AND week = %s", [term, week])
    d[FEATURES] = d[FEATURES].astype(float)
    return d


# ---------------------------------------------------------------------------
# Outcome audit
# ---------------------------------------------------------------------------


def _mean_pred(y_true, y_pred, prob):
    return float(np.mean(prob))


def _observed_rate(y_true, y_pred):
    return float(np.mean(y_true))


def _count(y_true, y_pred):
    return len(y_true)


def _precision(y_true, y_pred):
    return precision_score(y_true, y_pred, zero_division=0)


def group_metrics(d: pd.DataFrame, attr: str) -> pd.DataFrame:
    """Per-group metrics for one attribute with Fairlearn's MetricFrame. `d` has prob, band, at_risk, <attr>."""
    d = d.dropna(subset=[attr])
    y_true, flag = d["at_risk"].astype(int).to_numpy(), (d["band"] != "Low").astype(int).to_numpy()
    mf = MetricFrame(
        metrics={"flag_rate": selection_rate, "recall": true_positive_rate, "fpr": false_positive_rate,
                 "precision": _precision, "mean_pred": _mean_pred, "observed_rate": _observed_rate, "n": _count},
        y_true=y_true, y_pred=flag, sensitive_features=d[attr].to_numpy(),
        sample_params={"mean_pred": {"prob": d["prob"].to_numpy()}})
    out = mf.by_group.copy()
    out.index.name = "group"
    out["miss_rate"] = 1 - out["recall"]
    out["calibration_gap"] = out["mean_pred"] - out["observed_rate"]
    enrol = d.drop_duplicates(["student_key", "section_id"]).groupby(attr)["at_risk"]
    out["n_enrol"] = enrol.size()
    out["n_pos_enrol"] = enrol.sum()
    out["n_neg_enrol"] = out["n_enrol"] - out["n_pos_enrol"]
    return out.reset_index()


def gaps_vs_rest(d: pd.DataFrame, attr: str, boot: int = 300, seed: int = 0) -> pd.DataFrame:
    """Each group minus everyone else (flag rate, recall, FPR), with a family-wise 95% interval.

    Students are resampled as a whole (all their subjects and weeks), because their rows are not independent.
    About 45 comparisons are made per run, so the interval is gap +/- FAMILY_Z bootstrap standard errors
    (Bonferroni: two-sided 0.001), which keeps the chance of any false alarm at roughly 5%.
    """
    d = d.dropna(subset=[attr])
    flag = (d["band"] != "Low").to_numpy()
    pos = d["at_risk"].to_numpy(bool)
    per = pd.DataFrame({"s": d["student_key"], "n": 1.0, "f": flag, "p": pos, "fp": flag & pos, "q": ~pos,
                        "fq": flag & ~pos}).groupby("s").sum()
    C = per[["n", "f", "p", "fp", "q", "fq"]].to_numpy(float)
    members = d.drop_duplicates("student_key").set_index("student_key")[attr].reindex(per.index)
    rng = np.random.default_rng(seed)
    S = len(per)
    W = np.vstack([np.ones(S), rng.multinomial(S, np.full(S, 1 / S), size=boot)])  # row 0 = observed data

    def rates(A):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.stack([A[:, 1] / A[:, 0], A[:, 3] / A[:, 2], A[:, 5] / A[:, 4]], axis=1)

    total = W @ C
    rows = []
    for g in members.dropna().unique():
        m = (members == g).to_numpy()
        inside = W @ (C * m[:, None])
        diff = rates(inside) - rates(total - inside)
        se = np.nanstd(diff[1:], axis=0, ddof=1)
        lo, hi = diff[0] - FAMILY_Z * se, diff[0] + FAMILY_Z * se
        rows.append({"group": g, **{f"{k}_gap_vs_rest": diff[0, i] for i, k in enumerate(["flag", "recall", "fpr"])},
                     **{f"{k}_gap_lo": lo[i] for i, k in enumerate(["flag", "recall", "fpr"])},
                     **{f"{k}_gap_hi": hi[i] for i, k in enumerate(["flag", "recall", "fpr"])}})
    return pd.DataFrame(rows)


def outcome_audit(pred: pd.DataFrame, demo: pd.DataFrame, boot: int = 300) -> pd.DataFrame:
    d = pred.merge(demo, on="student_key", how="inner")
    parts = []
    for attr in GROUP_ATTRS:
        g = group_metrics(d, attr).merge(gaps_vs_rest(d, attr, boot), on="group", how="left")
        parts.append(g.assign(group_attr=attr))
    out = pd.concat(parts, ignore_index=True)
    overall = float(d["prob"].mean() - d["at_risk"].mean())   # global drift is a model-health issue, not fairness
    out["calibration_gap_vs_overall"] = out["calibration_gap"] - overall
    return out


def outcome_alerts(table: pd.DataFrame) -> list[dict]:
    """One alert per attribute and metric (the worst group), among groups with enough enrolments."""
    alerts = []
    for attr, t in table.groupby("group_attr"):
        t = t[t["n_enrol"] >= MIN_SUPPORT]
        for metric, key in [("flag_rate_gap", "flag"), ("recall_gap", "recall"), ("fpr_gap", "fpr")]:
            tol = THRESHOLDS[metric]
            gap, lo, hi = t[f"{key}_gap_vs_rest"], t[f"{key}_gap_lo"], t[f"{key}_gap_hi"]
            hit = t[((gap >= tol) & (lo > 0)) | ((gap <= -tol) & (hi < 0))]
            if len(hit):
                worst = hit.loc[hit[f"{key}_gap_vs_rest"].abs().idxmax()]
                detail = "; ".join(f"{r['group']} {r[f'{key}_gap_vs_rest']:+.3f} (interval {r[f'{key}_gap_lo']:+.3f} "
                                   f"to {r[f'{key}_gap_hi']:+.3f})" for _, r in hit.iterrows())
                alerts.append({"group_attr": attr, "metric": metric, "gap": float(worst[f"{key}_gap_vs_rest"]),
                               "threshold": tol, "detail": detail + " vs everyone else"})
        cal = t[t["calibration_gap_vs_overall"].abs() >= THRESHOLDS["calibration_gap"]]
        if len(cal):
            worst = cal.loc[cal["calibration_gap_vs_overall"].abs().idxmax()]
            alerts.append({"group_attr": attr, "metric": "calibration_gap",
                           "gap": float(worst["calibration_gap_vs_overall"]),
                           "threshold": THRESHOLDS["calibration_gap"],
                           "detail": "; ".join(f"{r['group']}: predicted {r['mean_pred']:.3f}, observed "
                                               f"{r['observed_rate']:.3f}" for _, r in cal.iterrows())})
    return alerts


# ---------------------------------------------------------------------------
# Proxy audit
# ---------------------------------------------------------------------------


def proxy_audit(feat: pd.DataFrame, demo: pd.DataFrame, features: list[str] | None = None, seed: int = 0,
                joint: bool = True, attrs: list[str] | None = None) -> pd.DataFrame:
    """Per feature and attribute: abs_corr, smd and mutual_info; per attribute: joint_auc of all features."""
    features = list(features or FEATURES)
    d = feat.merge(demo, on="student_key", how="inner").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    rows = []
    for attr in attrs or GROUP_ATTRS:
        sizes = d[attr].value_counts()
        keep = d[attr].isin(sizes[sizes >= MIN_SUPPORT].index)
        dd = d[keep].reset_index(drop=True)
        if dd[attr].nunique() < 2:
            continue
        Xd = dd[features].astype(float)
        filled = Xd.fillna(Xd.median()).fillna(0.0)
        smd, corr = np.zeros(len(features)), np.zeros(len(features))
        for g in dd[attr].unique():
            m = (dd[attr] == g).to_numpy()
            diff = filled[m].mean() - filled[~m].mean()
            pooled = np.sqrt((filled[m].var() + filled[~m].var()) / 2).replace(0, np.nan)
            smd = np.maximum(smd, np.nan_to_num((diff / pooled).abs().to_numpy()))
            corr = np.maximum(corr, np.nan_to_num((filled.corrwith(pd.Series(m.astype(float), index=filled.index))
                                                   .abs()).to_numpy()))
        y = LabelEncoder().fit_transform(dd[attr])
        sample = rng.choice(len(dd), min(5000, len(dd)), replace=False)
        mi = mutual_info_classif(filled.iloc[sample], y[sample], discrete_features=False, random_state=seed)
        for f, s_, c_, m_ in zip(features, smd, corr, mi, strict=True):
            rows += [(attr, f, "smd", float(s_)), (attr, f, "abs_corr", float(c_)), (attr, f, "mutual_info", float(m_))]
        if joint:
            clf = HistGradientBoostingClassifier(max_iter=60, max_depth=4, random_state=seed)
            proba = cross_val_predict(clf, Xd, y, groups=dd["student_key"], cv=GroupKFold(3), method="predict_proba")
            auc = (roc_auc_score(y, proba[:, 1]) if proba.shape[1] == 2
                   else roc_auc_score(y, proba, multi_class="ovr", average="macro"))
            rows.append((attr, "(all features)", "joint_auc", float(auc)))
    return pd.DataFrame(rows, columns=["group_attr", "feature", "metric", "value"])


def proxy_alerts(proxy: pd.DataFrame) -> list[dict]:
    alerts = []
    for attr, t in proxy.groupby("group_attr"):
        smd = t[t["metric"] == "smd"].sort_values("value", ascending=False)
        hot = smd[smd["value"] >= THRESHOLDS["proxy_smd"]]
        if len(hot):
            alerts.append({"group_attr": attr, "metric": "proxy_smd", "gap": float(hot["value"].iloc[0]),
                           "threshold": THRESHOLDS["proxy_smd"],
                           "detail": ", ".join(f"{r.feature} ({r.value:.2f})" for r in hot.head(5).itertuples())})
        auc = t[t["metric"] == "joint_auc"]
        if len(auc) and auc["value"].iloc[0] >= THRESHOLDS["proxy_joint_auc"]:
            alerts.append({"group_attr": attr, "metric": "proxy_joint_auc", "gap": float(auc["value"].iloc[0]),
                           "threshold": THRESHOLDS["proxy_joint_auc"],
                           "detail": f"model inputs predict {GROUP_ATTRS[attr].lower()} with AUC "
                                     f"{auc['value'].iloc[0]:.2f} (0.50 = no signal)"})
    return alerts


# ---------------------------------------------------------------------------
# Orchestration and storage
# ---------------------------------------------------------------------------


def make_run(pred: pd.DataFrame, demo: pd.DataFrame, feat: pd.DataFrame, *, version: str, term: str, scenario: str,
             features: list[str] | None = None, weeks=EVAL_WEEKS, boot: int = 300) -> Run:
    """Evaluate predictions (prob, band, at_risk per student/section/week) and the model's input features."""
    features = list(features or FEATURES)
    groups = outcome_audit(pred, demo, boot)
    proxy = proxy_audit(feat, demo, features)
    alerts = pd.DataFrame(outcome_alerts(groups) + proxy_alerts(proxy),
                          columns=["group_attr", "metric", "gap", "threshold", "detail"])
    run_id = f"{version}:{term}:{scenario}@{datetime.now(UTC):%Y%m%dT%H%M%S}"
    return Run(run_id, version, term, scenario, tuple(weeks), groups, alerts, proxy, features)


def monitor(conn, term: str, version: str, scenario: str = "monitor", boot: int = 300) -> Run:
    return make_run(prediction_frame(conn, term, version), fetch_demographics(conn), feature_frame(conn, term),
                    version=version, term=term, scenario=scenario, boot=boot)


def write_run(conn, run: Run) -> None:
    from etl.load_synthetic import copy_frame

    long = run.groups.melt(id_vars=["group_attr", "group", "n"], value_vars=STORED_METRICS, var_name="metric",
                           value_name="value")
    long = long[long["metric"] != "n"].assign(run_id=run.run_id, model_version=run.model_version, term=run.term,
                                              scenario=run.scenario, weeks=",".join(map(str, run.weeks)))
    long["n"] = long["n"].astype(int)
    n_rows = run.groups[["group_attr", "group", "n"]].rename(columns={"n": "value"}).assign(metric="n")
    n_rows = n_rows.assign(n=n_rows["value"].astype(int), run_id=run.run_id, model_version=run.model_version,
                           term=run.term, scenario=run.scenario, weeks=",".join(map(str, run.weeks)))
    cols = ["run_id", "model_version", "term", "scenario", "weeks", "group_attr", "group", "metric", "value", "n"]
    copy_frame(conn, "ml.fairness_runs", pd.concat([long, n_rows])[cols])
    if len(run.alerts):
        copy_frame(conn, "ml.fairness_alerts", run.alerts.assign(run_id=run.run_id)[
            ["run_id", "group_attr", "metric", "gap", "threshold", "detail"]])
    copy_frame(conn, "ml.proxy_audit", run.proxy.assign(run_id=run.run_id)[
        ["run_id", "group_attr", "feature", "metric", "value"]])


def summarise(run: Run) -> str:
    if run.alerts.empty:
        return "no alerts"
    return "; ".join(f"{r.group_attr}/{r.metric} {r.gap:.2f}" for r in run.alerts.itertuples())


def monitor_all(terms: list[str] | None = None, version: str | None = None, boot: int = 300, write: bool = True,
                log=print) -> list[Run]:
    import psycopg

    from config import settings
    from ml.predict import latest_version
    from ml.terms import load_terms

    version = version or latest_version()
    cfg = load_terms()
    labels = {"bias_proof": "bias-on", "bias_holdout": "bias-on (held-out)"}
    scenario_of = {c["term"]: labels.get(split, "monitor") for split, c in cfg.items()}
    runs = []
    with psycopg.connect(settings.audit_conninfo()) as conn:
        have = [t for (t,) in conn.execute("SELECT DISTINCT term FROM ml.predictions WHERE model_version = %s"
                                           " ORDER BY term", [version])]
        for term in terms or have:
            run = monitor(conn, term, version, scenario_of.get(term, "monitor"), boot)
            if write:
                write_run(conn, run)
            runs.append(run)
            log(f"{term} [{run.scenario}] {version}: {summarise(run)}")
        conn.commit()
    return runs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="monitor a model's predictions and store the results")
    r.add_argument("--terms", nargs="*")
    r.add_argument("--version")
    r.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    monitor_all(a.terms, a.version, write=not a.no_write)


if __name__ == "__main__":
    main()
