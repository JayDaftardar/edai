"""Fairness proof and mitigation: show the monitor catches the planted commuter bias, remove the proxy inputs it
points at, retrain, and re-measure (fairness and accuracy cost).

Steps (writes docs/fairness.md, ml/artifacts/<version>-fair/ and stores every run in ml.fairness_*):
  1. Monitor every term with the current model (unbiased terms are the false-alarm baseline; the bias_proof term
     is the same cohort as the test term with --bias on).
  2. Greedily drop the model input with the largest standardised difference between groups on the bias term,
     until the monitor raises no proxy alert for that attribute.
  3. Retrain the classifier without those inputs (same hyperparameters, same training/tuning/calibration data),
     then compare against the original model on the bias term and on the unbiased test term.

The mitigated model is a candidate for review, not deployed automatically: it trades some recall for fairness.

Usage:
    python -m ml.mitigate
    python -m ml.mitigate --attr commuter
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import psycopg

from config import ROOT, settings
from features.build_features import FEATURES
from ml import evaluate as ev
from ml import fairness as fa
from ml.data import load_dataset, split_by_student
from ml.fairness_report import render
from ml.predict import latest_version
from ml.terms import load_terms
from ml.train import ARTIFACTS
from ml.train_classifier import calibrate, train_xgb

DOC = ROOT / "docs" / "fairness.md"


def choose_features(feat: pd.DataFrame, demo: pd.DataFrame, attr: str, log=print) -> tuple[list[str], list[dict]]:
    """Drop the most group-dependent input until the proxy monitor is quiet for `attr`. Returns (kept, trace)."""
    keep, trace = list(FEATURES), []
    while True:
        smd = fa.proxy_audit(feat, demo, keep, attrs=[attr], joint=False).query("metric == 'smd'")
        top = smd.sort_values("value", ascending=False).iloc[0]
        quiet = top["value"] < fa.THRESHOLDS["proxy_smd"]
        auc = None
        if quiet:  # inputs may still predict the attribute jointly even when no single one is flagged
            full = fa.proxy_audit(feat, demo, keep, attrs=[attr], joint=True)
            auc = float(full.query("metric == 'joint_auc'")["value"].iloc[0])
            if auc < fa.THRESHOLDS["proxy_joint_auc"]:
                trace.append({"step": len(trace), "dropped": "(none: monitor quiet)", "max_smd": float(top["value"]),
                              "joint_auc": auc})
                return keep, trace
            top = smd.sort_values("value", ascending=False).iloc[0]
        step = {"step": len(trace), "dropped": top["feature"], "max_smd": float(top["value"]), "joint_auc": auc}
        trace.append(step)
        log(f"  drop {top['feature']} (smd {top['value']:.2f}" + (f", joint AUC {auc:.2f}" if auc else "") + ")")
        keep.remove(top["feature"])


def prediction_rows(df: pd.DataFrame, risk) -> pd.DataFrame:
    prob = risk.prob(df)
    return df.assign(prob=prob, band=risk.band(prob), score=risk.raw(df)).loc[
        :, ["student_key", "section_id", "week", "prob", "band", "score", "at_risk", "primary_cause", "onset_week",
            "final_mark"]]


def fairness_run(rows: pd.DataFrame, df: pd.DataFrame, demo, *, version, term, scenario, features) -> fa.Run:
    pred = rows[rows["week"].isin(fa.EVAL_WEEKS)].assign(at_risk=lambda d: d["at_risk"].astype(bool))
    feat = df[df["week"] == fa.PROXY_WEEK]
    return fa.make_run(pred, demo, feat, version=version, term=term, scenario=scenario, features=features)


def commuter_view(run: fa.Run) -> pd.DataFrame:
    g = run.groups[run.groups["group_attr"] == "commuter"].set_index("group")
    return g[["n_enrol", "flag_rate", "recall", "fpr", "precision", "mean_pred", "observed_rate"]]


def equal_volume(rows: pd.DataFrame, week: int, share: float = 0.25) -> dict:
    """Flag the top `share` of the week's enrolments by model score, so models are compared at the same volume
    (band cutoffs differ between models because calibration steps move them)."""
    w = rows[rows["week"] == week].reset_index(drop=True)
    flagged = np.zeros(len(w), bool)
    flagged[np.argsort(-w["score"].to_numpy(), kind="stable")[: int(np.ceil(share * len(w)))]] = True
    risky = w["at_risk"].astype(bool).to_numpy()
    by_cause = w[risky].assign(f=flagged[risky]).groupby("primary_cause")["f"].mean().drop("none", errors="ignore")
    return {"recall": float(flagged[risky].mean()), "false_alarm": float(flagged[~risky].mean()),
            "by_cause": by_cause.to_dict()}


def accuracy(rows: pd.DataFrame) -> dict:
    out = ev.overall(rows, rows["prob"].to_numpy())
    return {**{k: out[k] for k in ["pr_auc", "roc_auc", "brier", "recall_top25"]},
            "eq7": equal_volume(rows, 7), "eq8": equal_volume(rows, 8)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attr", default="commuter", choices=list(fa.GROUP_ATTRS))
    ap.add_argument("--version")
    a = ap.parse_args(argv)
    version = a.version or latest_version()
    cfg = load_terms()
    t_train, t_val, t_test, t_bias, t_hold = (cfg[k]["term"] for k in (
        "train", "validation", "test", "bias_proof", "bias_holdout"))
    risk = joblib.load(ARTIFACTS / version / "classifier.joblib")
    meta = json.loads((ARTIFACTS / version / "metadata.json").read_text())

    print(f"1. monitoring every term with {version}")
    runs = fa.monitor_all(version=version)

    with psycopg.connect(settings.conninfo()) as conn:
        data = {k: load_dataset(conn, [t]) for k, t in [("train", t_train), ("val", t_val), ("test", t_test),
                                                         ("bias", t_bias), ("hold", t_hold)]}
    with psycopg.connect(settings.audit_conninfo()) as conn:
        demo = fa.fetch_demographics(conn)

    print(f"2. choosing inputs to drop for {a.attr} (audit on {t_bias})")
    keep, trace = choose_features(data["bias"][data["bias"]["week"] == fa.PROXY_WEEK], demo, a.attr)
    dropped = [f for f in FEATURES if f not in keep]

    print(f"3. retraining without {len(dropped)} inputs: {dropped}")
    tune, cal = split_by_student(data["val"])
    grid = {k: [meta["classifier"]["params"][k]] for k in ("max_depth", "learning_rate", "min_child_weight")}
    model, params, _ = train_xgb(data["train"], tune, features=keep, grid=grid, log=lambda *_: None)
    fair = calibrate(model, params, cal, features=keep)
    fair_version = f"{version}-fair"
    out = ARTIFACTS / fair_version
    out.mkdir(exist_ok=True)
    joblib.dump(fair, out / "classifier.joblib")

    rows = {(m, k): prediction_rows(data[k], r) for m, r in [("orig", risk), ("fair", fair)]
            for k in ("test", "bias", "hold")}
    scen = {"orig": ("bias-on", version), "fair": ("bias-on + mitigation", fair_version)}
    audits = {
        "orig_hold": fairness_run(rows["orig", "hold"], data["hold"], demo, version=version, term=t_hold,
                                  scenario="bias-on (held-out)", features=list(FEATURES)),
        "fair_hold": fairness_run(rows["fair", "hold"], data["hold"], demo, version=fair_version, term=t_hold,
                                  scenario="bias-on + mitigation (held-out)", features=keep),
        "orig_bias": runs[[r.term for r in runs].index(t_bias)],
        "orig_test": runs[[r.term for r in runs].index(t_test)],
        "fair_bias": fairness_run(rows["fair", "bias"], data["bias"], demo, version=fair_version, term=t_bias,
                                  scenario=scen["fair"][0], features=keep),
        "fair_test": fairness_run(rows["fair", "test"], data["test"], demo, version=fair_version, term=t_test,
                                  scenario="monitor", features=keep),
    }
    with psycopg.connect(settings.audit_conninfo()) as conn:
        for key in ("fair_bias", "fair_test", "orig_hold", "fair_hold"):
            fa.write_run(conn, audits[key])
        conn.commit()
    acc = {k: accuracy(rows[k]) for k in rows if k[1] == "test"}

    (out / "metadata.json").write_text(json.dumps({
        "version": fair_version, "base_version": version, "created_at": datetime.now().isoformat(timespec="seconds"),
        "attribute": a.attr, "dropped_features": dropped, "features": keep, "trace": trace, "params": params,
        "alerts": {k: audits[k].alerts[["group_attr", "metric", "gap"]].to_dict("records") for k in audits},
        "accuracy": {f"{m}_{k}": v for (m, k), v in acc.items()}}, indent=2, default=float) + "\n")
    DOC.write_text(render(version, fair_version, cfg, runs, audits, trace, dropped, acc, a.attr),
                   encoding="utf-8")
    for k, r in audits.items():
        print(f"{k}: {fa.summarise(r)}")
    print(f"accuracy test: orig PR-AUC {acc['orig', 'test']['pr_auc']:.3f} -> fair {acc['fair', 'test']['pr_auc']:.3f}")
    print(f"wrote {DOC} and {out}")


if __name__ == "__main__":
    main()
