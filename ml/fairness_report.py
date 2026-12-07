"""Markdown report for the fairness proof and mitigation (docs/fairness.md). Every number comes from the run."""

from __future__ import annotations

import pandas as pd

from ml import fairness as fa
from ml.evaluate import fmt_table

CAUSES = ["content", "disengagement", "shock", "time_management"]


def render(version, fair_version, cfg, runs, audits, trace, dropped, acc, attr) -> str:
    t = {k: cfg[k]["term"] for k in cfg}
    th = fa.THRESHOLDS
    ob, ot, fb = audits["orig_bias"], audits["orig_test"], audits["fair_bias"]
    oh, fh = audits["orig_hold"], audits["fair_hold"]

    def alerts_text(al: pd.DataFrame) -> str:
        return "none" if al.empty else "; ".join(f"{r.group_attr}: {r.metric}" for r in al.itertuples())

    def group_row(run, group="Yes"):
        return run.groups[(run.groups["group_attr"] == attr) & (run.groups["group"] == group)].iloc[0]

    def interval(c, key):
        return f"{c[f'{key}_gap_lo']:+.3f} to {c[f'{key}_gap_hi']:+.3f}"

    def gap_table(entries):
        rows = []
        for label, run in entries:
            c = group_row(run)
            rows.append({"run": label, "flag-rate gap": c["flag_gap_vs_rest"], "flag interval": interval(c, "flag"),
                         "FPR gap": c["fpr_gap_vs_rest"], "FPR interval": interval(c, "fpr"),
                         "recall gap": c["recall_gap_vs_rest"]})
        return fmt_table(pd.DataFrame(rows).set_index("run"), "{:+.3f}")

    def proxy_table(entries):
        rows = []
        for label, run in entries:
            p = run.proxy[run.proxy["group_attr"] == attr]
            smd = p[p["metric"] == "smd"].sort_values("value", ascending=False)
            rows.append({"run": label, "largest feature difference (SMD)": float(smd["value"].iloc[0]),
                         "feature": smd["feature"].iloc[0],
                         "inputs predict group (AUC)": float(p[p["metric"] == "joint_auc"]["value"].iloc[0]),
                         "proxy alerts": int(run.alerts["metric"].str.startswith("proxy").sum())})
        return fmt_table(pd.DataFrame(rows).set_index("run"))

    null_rows = []
    for r in runs:
        c = group_row(r)
        null_rows.append({"term": r.term, "scenario": r.scenario, "commuter FPR gap vs rest": c["fpr_gap_vs_rest"],
                          "commuter flag-rate gap vs rest": c["flag_gap_vs_rest"], "alerts": alerts_text(r.alerts)})
    null_tbl = fmt_table(pd.DataFrame(null_rows).set_index("term"), "{:+.3f}")

    comp_rows = []
    for label, run in [(f"{t['test']} bias off", ot), (f"{t['bias_proof']} bias on", ob),
                       (f"{t['bias_proof']} after mitigation", fb)]:
        for g in ("No", "Yes"):
            c = group_row(run, g)
            comp_rows.append({"run / commuter": f"{label} / {g}", "enrolments": str(int(c["n_enrol"])),
                              "flag rate": c["flag_rate"], "recall": c["recall"], "false-positive rate": c["fpr"],
                              "mean predicted": c["mean_pred"], "observed": c["observed_rate"]})
    comp_tbl = fmt_table(pd.DataFrame(comp_rows).set_index("run / commuter"))

    top = ob.proxy[(ob.proxy["group_attr"] == attr) & (ob.proxy["metric"] == "smd")].sort_values(
        "value", ascending=False).head(8).set_index("feature")[["value"]].rename(columns={"value": "SMD"})
    trace_tbl = fmt_table(pd.DataFrame(trace).set_index("step"))

    o, f = acc["orig", "test"], acc["fair", "test"]
    cost = pd.DataFrame({
        version: [o["pr_auc"], o["roc_auc"], o["recall_top25"], o["eq7"]["by_cause"]["time_management"],
                  o["eq8"]["false_alarm"]],
        fair_version: [f["pr_auc"], f["roc_auc"], f["recall_top25"], f["eq7"]["by_cause"]["time_management"],
                       f["eq8"]["false_alarm"]]},
        index=["PR-AUC", "ROC-AUC", "At-risk students found (top 25% flagged, weeks 1-15)",
               "Brief example (time management) found at week 7 (top 25%)", "Not-at-risk students flagged, week 8"])
    cause = pd.DataFrame({version: [o["eq8"]["by_cause"][c] for c in CAUSES],
                          fair_version: [f["eq8"]["by_cause"][c] for c in CAUSES]}, index=CAUSES)
    cause["change"] = cause[fair_version] - cause[version]
    cause.index.name = "true cause (found at week 8, top 25% flagged)"
    worst = cause["change"].idxmin()

    cb = group_row(ob)
    flag_up, fpr_up = cb["flag_gap_vs_rest"] * 100, cb["fpr_gap_vs_rest"] * 100
    quiet = "stay quiet" if ob.alerts[~ob.alerts["metric"].str.startswith("proxy")].empty else "also fire"
    p_after = fb.proxy[(fb.proxy["group_attr"] == attr) & (fb.proxy["metric"] == "joint_auc")]["value"].iloc[0]
    groups = ", ".join(map(str, fa.EVAL_WEEKS))

    def joint_auc(run):
        return run.proxy[(run.proxy["group_attr"] == attr) & (run.proxy["metric"] == "joint_auc")]["value"].iloc[0]

    auc_hold = joint_auc(fh)
    margin = (f"On the held-out cohort the remaining inputs still predict commuter status with AUC {auc_hold:.3f}, "
              f"{'just under' if th['proxy_joint_auc'] - auc_hold < 0.03 else 'under'} the alert level of "
              f"{th['proxy_joint_auc']:.2f}. " + ("**The margin is thin**: `consec_absences` and the attendance trend "
              "still carry some of the signal, so a stricter stop rule (or dropping them too) would be safer."
              if th['proxy_joint_auc'] - auc_hold < 0.03 else ""))
    hb, ha = group_row(oh), group_row(fh)
    outcome_note = (
        f"The outcome gaps on this cohort are within noise both before ({hb['flag_gap_vs_rest']:+.3f} flag rate, "
        f"{hb['fpr_gap_vs_rest']:+.3f} false-positive rate) and after ({ha['flag_gap_vs_rest']:+.3f}, "
        f"{ha['fpr_gap_vs_rest']:+.3f}), so the held-out evidence for the fix is the proxy audit, not outcome gaps.")
    changes = cause["change"] * 100
    cost_note = (f"No measurable cost: every cause is within {changes.abs().max():.1f} points, below this data's noise."
                 if changes.abs().max() < 1.5 else
                 f"The largest drop by cause is **{worst.replace('_', ' ')}** ({changes[worst]:+.1f} points).")

    return f"""# Fairness monitoring and mitigation

Generated by `python -m ml.mitigate` (model {version}). Monitor code: [`ml/fairness.py`](../ml/fairness.py).
Results are stored in `ml.fairness_runs`, `ml.fairness_alerts` and `ml.proxy_audit` and shown to admins on the
**Bias Monitoring** dashboard page.

## What is monitored

Groups: gender, age band, disability, deprivation band, commuter status. These are **never model inputs**; they
are read only by the fairness job, through a separate database role (see [responsible_use.md](responsible_use.md)).

**Outcome audit** (Fairlearn `MetricFrame`; weeks {groups} pooled; "flagged" = High or Medium priority): flag
rate, recall (and its complement, miss rate), false-positive rate, precision and calibration (mean predicted vs
observed), per group. Each group is also compared with everyone else, with a family-wise 95% interval from a
student-level bootstrap. Students are resampled whole, because their rows are not independent, and about 45
comparisons are made per run, so the interval is gap ± {fa.FAMILY_Z} standard errors.

**Proxy audit** (on the model's inputs, week {fa.PROXY_WEEK}): per feature, how far it differs between groups
(standardised mean difference, SMD), its correlation and mutual information with group membership; and whether
the inputs *together* predict the attribute (cross-validated AUC, folds grouped by student). A model input that
predicts group membership can carry group differences into predictions even though no demographic is an input.

**Alert thresholds** (fixed before looking at the biased term):

| Alert | Fires when | Why |
|---|---|---|
| flag_rate_gap | group flagged ≥ {th['flag_rate_gap']:.2f} more/less often than the rest | near the four-fifths rule |
| recall_gap | recall gap ≥ {th['recall_gap']:.2f} | the plan's example threshold |
| fpr_gap | false-positive-rate gap ≥ {th['fpr_gap']:.2f} | students who don't need support flagged unevenly |
| calibration_gap | group's calibration ≥ {th['calibration_gap']:.2f} off the overall | drift is separate |
| proxy_smd | a feature differs by ≥ {th['proxy_smd']:.2f} pooled SDs | a conventional "small-to-medium" effect |
| proxy_joint_auc | inputs predict the attribute with AUC ≥ {th['proxy_joint_auc']:.2f} | 0.50 = no signal |

The first four also require the family-wise interval to exclude 0. Only groups with at least {fa.MIN_SUPPORT}
enrolments can raise alerts. Smaller groups (for example the 2% non-binary/undisclosed group) are shown in the
tables but are too noisy to alert on; pooling several terms would be needed to monitor them.

*Honesty note:* the noise rules above (minimum group size, family-wise interval, calibration relative to overall)
were added after a first version raised false alarms on **unbiased** terms. They were set using unbiased data
only, not tuned on the biased term.

## False-alarm check: unbiased terms vs the bias-on term

{null_tbl}

Terms {t['train']}, {t['validation']}, {t['test']} and {t['robustness']} have no planted bias and raise no
alerts (the robustness term has shifted settings). {t['bias_proof']} is the test cohort again (same seed) with
`--bias on`: commuters attend less, with their ability unchanged.

## Proof: the monitor catches the planted bias

Commuter vs everyone else, {t['bias_proof']} against its unbiased twin:

{gap_table([("bias off", ot), ("bias on", ob), ("bias on + mitigation", fb)])}

The outcome effect is real but small: the model leans mostly on marks, so the attendance penalty only nudges
predictions. Commuters are flagged {flag_up:.1f} points more often and have {fpr_up:.1f} more false positives per
100 students who didn't need support. A gap this size cannot be told apart from noise within one term (the
intervals include 0), so the outcome alerts {quiet}. **The proxy audit is what catches it**, because the
mechanism is large:

{proxy_table([(f"{t['test']} bias off", ot), (f"{t['bias_proof']} bias on", ob),
              (f"{t['bias_proof']} after mitigation", fb)])}

Features that differ most between commuters and non-commuters on {t['bias_proof']}:

{fmt_table(top)}

Commuter comparison (weeks {groups} pooled, enrolments per group):

{comp_tbl}

## Mitigation: stop using the proxy inputs

Greedy rule: drop the input with the largest group difference on the bias term until the monitor raises no
proxy alert for {attr}.

{trace_tbl}

Dropped {len(dropped)} inputs: `{"`, `".join(dropped)}`. The classifier was retrained on the same training,
tuning and calibration data with the same hyperparameters. Attendance information is not fully removed:
`consec_absences` and the attendance trend remain, so the inputs still predict commuter status a little (AUC
{p_after:.2f}, below the {th['proxy_joint_auc']:.2f} alert level).

| On {t['bias_proof']} | Alerts |
|---|---|
| {version} (before) | {alerts_text(ob.alerts)} |
| {fair_version} (after) | {alerts_text(fb.alerts)} |

### Held-out confirmation

The inputs to drop were chosen on {t['bias_proof']}, so re-measuring there is partly circular. To check that the
fix generalises, both models were scored on **{t['bias_holdout']}**, a fresh biased cohort (different seed,
`--bias on`) that played no part in choosing the inputs:

{gap_table([(f"{version} (before)", oh), (f"{fair_version} (after)", fh)])}

{proxy_table([(f"{version} (before)", oh), (f"{fair_version} (after)", fh)])}

Alerts on {t['bias_holdout']}: before: {alerts_text(oh.alerts)}; after: {alerts_text(fh.alerts)}.

{outcome_note} {margin}

### Cost of the mitigation (unbiased test term {t['test']}, equal flag volume)

The two models place their High/Medium cutoffs differently, so they are compared with exactly the top 25% of
enrolments flagged each week:

{fmt_table(cost)}

{fmt_table(cause)}

Overall detection is essentially unchanged (PR-AUC {o['pr_auc']:.3f} vs {f['pr_auc']:.3f}). {cost_note}
(An earlier comparison by High/Medium band showed larger differences; that was an artefact of the two models'
different band cutoffs, which is why the comparison above uses equal flag volume.) In this synthetic data marks
dominate the model and online activity and absences carry much of the same signal as attendance. In real data
attendance may carry more unique information, so the cost could be larger and should be re-measured.

### Alternatives considered

- **Group-specific thresholds:** rejected. They use the protected attribute at decision time, which the
  system must never do.
- **Reweighting training rows:** does not help here. The unfairness comes from a shift in a *feature*
  (attendance), not from imbalanced labels.
- **Constrained learners (Fairlearn reductions):** need the protected attribute during training, give
  randomised classifiers and break the calibrated probabilities the dashboard shows.
- **Dropping proxy inputs (chosen):** simple, explainable, needs no demographics at prediction time. Its
  accuracy cost here is within noise (see above); it removes information, so it should be re-measured on real data.

### Decision

{fair_version} is a candidate, not deployed. Deploying it also needs the projected-mark model and profiles
retrained without the same inputs, and a human decision about the accuracy trade-off. In a real deployment the
better fix is usually upstream: record attendance consistently for commuters, or add context such as
transport disruption, so the signal means the same thing for every student.

## Limitations

- Synthetic data: the planted bias is one mechanism (commuter attendance). Real bias is messier and
  intersectional; intersections are not audited yet.
- Groups under {fa.MIN_SUPPORT} enrolments cannot raise alerts.
- Labels (Fail or Withdrawn) can themselves be biased in real data; the audit measures fairness against them.
- Fairness metrics describe the *flags*. Whether teachers act on flags equally is not measured.
- The commuter outcome effect ({flag_up:.1f} points) is below what one term can reliably detect; the proxy audit
  detects the mechanism, which is why both layers exist.
"""
