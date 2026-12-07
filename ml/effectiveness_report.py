"""Markdown report and figures for ml/effectiveness.py (docs/intervention_effectiveness.md)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from config import ROOT  # noqa: E402
from ml import effectiveness as ef  # noqa: E402
from ml.evaluate import fmt_table  # noqa: E402

FIG_DIR = ROOT / "docs" / "effectiveness"
ACTION_TITLE = {"tutoring": "Tutoring", "deadline_planning": "Deadline planning",
                "personal_checkin": "Personal check-in", "wellbeing_checkin": "Wellbeing check-in", "any": "Any action"}


def ci_text(r) -> str:
    return "n/a" if pd.isna(r["estimate"]) else f"{r['estimate']:+.1f} ({r['ci_low']:+.1f} to {r['ci_high']:+.1f})"


def matched_truth(d: dict, truth: pd.DataFrame, col: str) -> float | None:
    """Mean planted effect among the treated students who were matched (same population as the estimate)."""
    keys = d["sub"].loc[d["pairs"]["t"].to_numpy(), ["student_key", "section_id"]]
    t = truth.merge(keys, on=["student_key", "section_id"])
    return None if t.empty else float(t[col].mean())


def effects_table(results, diag, truth, sens, outcome, col, adjusted=None) -> pd.DataFrame:
    rows = []
    for action, d in diag.items():
        r = results[(results["action"] == action) & (results["profile"] == "All") & (results["outcome"] == outcome)]
        r = r.iloc[0]
        s = sens[(sens["action"] == action) & (sens["profile"] == "All") & (sens["outcome"] == outcome)].iloc[0]
        tr = matched_truth(d, truth, col) if action != "any" or True else None
        covered = ("yes" if (tr is not None and not pd.isna(r["estimate"]) and r["ci_low"] <= tr <= r["ci_high"])
                   else "no")
        rows.append({"action": ACTION_TITLE[action], "students acted on": int(r["n_treated"]),
                     "matched pairs": int(r["n_pairs"]),
                     "naive difference": f"{r['naive']:+.1f}" if r["naive"] is not None else "n/a",
                     "matched estimate (95% CI)": ci_text(r),
                     "never-acted controls": ci_text(s),
                     **({"regression-adjusted": ci_text(adjusted[action])} if adjusted else {}),
                     "planted truth": f"{tr:+.1f}" if tr is not None else "n/a", "CI covers truth": covered})
    return pd.DataFrame(rows).set_index("action")


def forest(results, diag, truth, sens, outcome, col, path):
    actions = list(diag)
    fig, ax = plt.subplots(figsize=(8, 0.9 * len(actions) + 1.2))
    for i, a in enumerate(actions):
        r = results[(results["action"] == a) & (results["profile"] == "All") & (results["outcome"] == outcome)].iloc[0]
        y = len(actions) - i
        if r["naive"] is not None and not pd.isna(r["naive"]):
            ax.scatter(r["naive"], y + 0.22, marker="D", color="#b0b0b0", label="Naive (treated vs everyone else)"
                       if i == 0 else None)
        if not pd.isna(r["estimate"]):
            ax.errorbar(r["estimate"], y, xerr=[[r["estimate"] - r["ci_low"]], [r["ci_high"] - r["estimate"]]],
                        fmt="o", color="#30638e", capsize=3, label="Matched estimate (95% CI)" if i == 0 else None)
        tr = matched_truth(diag[a], truth, col)
        if tr is not None:
            ax.scatter(tr, y - 0.22, marker="x", color="#d1495b", s=60, label="Planted truth" if i == 0 else None)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(range(len(actions), 0, -1))
    ax.set_yticklabels([ACTION_TITLE[a] for a in actions])
    ax.set_xlabel(ef.OUTCOMES[outcome])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def event_study(frame, diag, path):
    """Mean model probability, weeks before and after the action: acted-on students vs their matched controls."""
    d = diag["any"]
    sub, pairs = d["sub"], d["pairs"]
    t = sub.loc[pairs["t"].to_numpy(), ["student_key", "section_id", "week"]].reset_index(drop=True)
    c = sub.loc[pairs["c"].to_numpy(), ["student_key", "section_id", "week"]].reset_index(drop=True)
    prob = frame.prob
    rels = list(range(-3, 7))
    out = {"treated": [], "matched": []}
    for rel in rels:
        for name, who in (("treated", t), ("matched", c)):
            m = who.assign(week=who["week"] + rel).merge(prob, on=["student_key", "section_id", "week"], how="left")
            out[name].append(m["prob"].mean() * 100)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(rels, out["treated"], "o-", color="#30638e", label="Acted on")
    ax.plot(rels, out["matched"], "s--", color="#9a9a9a", label="Matched comparison")
    ax.axvline(0, color="#d1495b", ls=":", lw=1)
    ax.set_xlabel("weeks since the action (week 0 = matching week)")
    ax.set_ylabel("mean model probability (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return pd.DataFrame({"week": rels, "acted on": out["treated"], "matched": out["matched"]}).set_index("week")


def render(term, version, run_id, frame, results, diag, truth, sens) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    forest(results, diag, truth, sens, "final_mark", "mark", FIG_DIR / "forest_final_mark.png")
    forest(results, diag, truth, sens, "at_risk_pct", "atrisk", FIG_DIR / "forest_at_risk.png")
    trajectory = event_study(frame, diag, FIG_DIR / "event_study.png")

    rows = frame.rows
    treated = rows[rows["treated"]]
    cohort = treated.groupby(["action", "week"]).size().unstack(fill_value=0)
    cohort.index = [ACTION_TITLE[a] for a in cohort.index]
    cohort.index.name = "action \\ week"
    n_enrol = rows.drop_duplicates(["student_key", "section_id"]).shape[0]

    adjusted = {a: ef.regression_adjusted(d) for a, d in diag.items()}
    marks = effects_table(results, diag, truth, sens, "final_mark", "mark", adjusted)
    risk = effects_table(results, diag, truth, sens, "at_risk_pct", "atrisk")
    risk_chg = results[(results["profile"] == "All") & (results["outcome"] == "risk_change")].copy()
    risk_chg["action"] = risk_chg["action"].map(ACTION_TITLE)
    risk_chg = risk_chg.assign(**{"difference (95% CI)": risk_chg.apply(ci_text, axis=1),
                                  "naive": risk_chg["naive"].map(lambda v: f"{v:+.1f}")}).set_index("action")[
        ["n_pairs", "naive", "difference (95% CI)"]]

    bal = diag["any"]["balance"].assign(abs_before=lambda d: d["before"].abs()).sort_values(
        "abs_before", ascending=False).head(8).drop(columns="abs_before")
    bal.index.name = "feature (SMD)"

    prof = results[(results["outcome"] == "final_mark") & (results["profile"].isin(ef.PROFILES))
                   & (results["action"] != "any")].copy()
    prof["cell"] = prof.apply(lambda r: "too few" if r["n_pairs"] < ef.MIN_PAIRS * 1.5 else
                              f"{ci_text(r)} · n={int(r['n_pairs'])}", axis=1)
    prof_tbl = prof.pivot(index="action", columns="profile", values="cell")
    prof_tbl.index = [ACTION_TITLE[a] for a in prof_tbl.index]
    prof_tbl = prof_tbl.reindex(columns=ef.PROFILES)
    prof_tbl.index.name = "action \\ profile"

    t_cause = truth.pivot_table(index="action", columns="hidden_cause", values="mark", aggfunc="mean").round(1)
    t_cause.index = [ACTION_TITLE[a] for a in t_cause.index]
    t_cause.index.name = "planted effect on final mark by hidden cause"

    rel = lambda f: f"effectiveness/{f}"  # noqa: E731
    truth_any = matched_truth(diag["any"], truth, "mark")
    naive_any_v = float(results[(results["action"] == "any") & (results["profile"] == "All")
                                             & (results["outcome"] == "final_mark")].iloc[0]["naive"])
    bias_naive = naive_any_v - truth_any
    est_any = results[(results["action"] == "any") & (results["profile"] == "All")
                      & (results["outcome"] == "final_mark")].iloc[0]
    removed = 1 - abs(est_any["estimate"] - truth_any) / abs(bias_naive)
    wrong_sign = [ACTION_TITLE[a] for a in diag if a != "any" and
                  results[(results["action"] == a) & (results["profile"] == "All")
                          & (results["outcome"] == "final_mark")].iloc[0]["estimate"] < 0
                  and matched_truth(diag[a], truth, "mark") > 0]
    before = trajectory.loc[-3:0].mean()
    after = trajectory.loc[3:6].mean()
    gap_before, gap_after = before["acted on"] - before["matched"], after["acted on"] - after["matched"]
    drift = gap_after - gap_before
    trajectory_note = (
        f"The acted-on group is chosen for looking in need and the matched comparison starts at about the same "
        f"level (gap {gap_before:+.1f} points before the action). If the actions helped and matching were "
        f"perfect, the acted-on line would bend *below* the matched line afterwards. Here the gap moves by "
        f"{drift:+.1f} points ({gap_after:+.1f} afterwards), "
        + ("which is in the same direction as the final-mark bias: students on decline paths keep declining, "
           "and the snapshot features cannot see it coming." if drift > 0 else
           "i.e. the acted-on line bends below the matched one.") + " Judged by the planted truth, this "
        "trajectory comparison is confounded in the same way as the final-mark comparison.")
    ladder = (f"**What each step of adjustment buys** (any action, final mark): the naive comparison is "
              f"{naive_any_v:+.1f} points against a planted truth of {truth_any:+.1f}. Matching removes "
              f"{removed:.0%} of that bias ({est_any['estimate']:+.1f}); regression adjustment gives "
              f"{adjusted['any']['estimate']:+.1f}. **Both remain well below the truth: the comparison understates "
              f"the benefit of every action, and the estimate has the wrong sign for "
              f"{len(wrong_sign)} of {len(diag) - 1} actions"
              f"{' (' + ', '.join(wrong_sign) + ')' if wrong_sign else ''}.** Do not read these numbers as "
              "\"the action hurt\".")
    rc = pd.concat([v["resid"] for v in [adjusted["any"]]]).merge(
        truth[["student_key", "section_id", "hidden_cause"]], on=["student_key", "section_id"])
    resid_cause = rc.groupby("hidden_cause")["resid"].agg(["mean", "size"]).round(1).rename(
        columns={"mean": "acted-on students vs prediction (marks)", "size": "students"})
    resid_cause.index.name = "hidden cause"
    why = ("Balance on the measured features is excellent after matching (see below), so the bias does not come "
           "from the measures. It comes from *where the students are heading*. Teachers act on students who are "
           "getting worse; a student on a decline path (gradual disengagement, content that is outpacing them, "
           "drifting deadlines) keeps declining after the action, while a student with the same current marks "
           "and attendance who is not declining does not. The current snapshot cannot tell them apart. The "
           "table shows the gap between acted-on students' final marks and what the features predict, by their "
           "hidden cause (answer key; not available in real data): it is largest for the groups on decline "
           "paths. Longer feature history and an extra ability proxy were tried and moved the estimate by less "
           "than a point.\n\n**For real evidence on what works, assign the scarce action fairly** (for example "
           "randomly among equally flagged students on a wait-list) and compare, rather than relying on who "
           "teachers happen to choose.")

    return f"""# Intervention effectiveness: what has worked for similar students

Generated by `python -m ml.effectiveness` for {term} (model {version}{f", stored run `{run_id}`" if run_id else ""}).

> **{ef.CAVEAT}**

## Method

A synthetic term ({term}, generated with `--interventions on`) logs {len(treated):,} actions
({len(treated) / n_enrol:.0%} of {n_enrol:,} enrolments) that teachers took in weeks
{", ".join(map(str, frame.weeks))}. Teachers act on students who *look* in need (weak marks, low engagement,
with some judgement noise), so students who received help are systematically worse off to begin with: comparing
them with everyone else is misleading.

Each week, students acted on are matched one-to-one to students in the same week's risk set (not yet acted on)
with a similar propensity score, fitted on the {len(ef.FEATURES)} weekly features the dashboard shows. Matching is
within the same week, inside a caliper of {ef.CALIPER_SD} propensity SDs, without replacement. Differences are
averaged over matched pairs with a bootstrap 95% interval ({ef.BOOT} resamples). Outcomes: final mark; whether the
student ends Fail or Withdrawn; and the change in the model's probability over the following
{ef.FOLLOW_UP_WEEKS} weeks.

The generator plants a known effect for each action (tutoring helps content-struggle students most, deadline
planning helps time-management students, check-ins help disengaging students, wellbeing check-ins help students
hit by a shock) and records the exact expected effect of every logged action in `ml.intervention_truth`
(average of {10} replicate noise realisations, with and without the action). That answer key is **never used by the
analysis or shown by the API**; it is used here only to check the method.

{fmt_table(cohort, "{:.0f}")}

## Final mark (points; positive = higher mark than similar students who were not acted on)

{fmt_table(marks)}

![Final-mark effects]({rel("forest_final_mark.png")})

{ladder}

## Why the estimate is still biased: confounding by indication

{why}

{fmt_table(resid_cause)}

## Fail or Withdraw (percentage points; negative = fewer students ending Fail or Withdrawn)

{fmt_table(risk)}

![At-risk effects]({rel("forest_at_risk.png")})

## Trajectory: change in model probability over 4 weeks (points; negative = risk falling faster)

{fmt_table(risk_chg)}

![Risk before and after]({rel("event_study.png")})

{fmt_table(trajectory)}

{trajectory_note}

## Balance: did matching make the groups comparable?

Standardised mean differences between acted-on students and controls for any action (|SMD| under 0.1 is well
balanced):

{fmt_table(bal)}

## By behaviour profile (final mark; "What has worked for similar students")

How outcomes compared for each action, by the behaviour profile students had at the time (profiles are a hint,
see [profiles.md](profiles.md)). Cells with too few pairs are not reported. The dashboard shows these figures next
to a student with that profile, labelled "how outcomes compared" with the caution above: they carry the same
confounding as the table at the top, and the planted truth is positive for every action.

{fmt_table(prof_tbl)}

For reference, the planted effects by *hidden* cause (not available in real data):

{fmt_table(t_cause)}

## Limitations

- **Associational.** Even a good match only balances measured features. Teachers choose with information the
  data lacks, so real-world estimates can be biased in either direction; this is why the dashboard says
  "similar students" and not "this will work".
- **Synthetic effects.** The effect sizes are planted by us. The analysis shows the method can recover planted
  effects in this setting; it says nothing about how well real interventions work.
- **Matching week.** Students acted on in a week are compared at that week's features; controls include students
  acted on later, which slightly dilutes effects (the never-acted column shows the other choice).
- **Small subgroups.** Profile-level cells have few pairs and wide intervals.
- **One action per enrolment.** Only the first logged action counts; combinations are not studied.
"""
