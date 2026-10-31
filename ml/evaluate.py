"""Evaluation of risk and mark models on a held-out term: overall, by week, by hidden cause, calibration."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)

REPORT_WEEKS = [4, 6, 8, 10, 12]
MIDTERM_WEEK = 8


def top_share(df: pd.DataFrame, prob: np.ndarray, share: float) -> tuple[float, float]:
    """Mean over weeks of recall / precision when the top `share` of each week's enrolments is flagged."""
    rec, prec = [], []
    for _, g in df.assign(p=prob).groupby("week"):
        k = math.ceil(share * len(g))
        top = g.nlargest(k, "p")
        rec.append(top["at_risk"].sum() / max(g["at_risk"].sum(), 1))
        prec.append(top["at_risk"].mean())
    return float(np.mean(rec)), float(np.mean(prec))


def ece(y, p, bins=10) -> float:
    """Expected calibration error with equal-width bins."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def overall(df, prob) -> dict:
    y = df["at_risk"].to_numpy(int)
    r10, p10 = top_share(df, prob, 0.10)
    r25, p25 = top_share(df, prob, 0.25)
    return {"pr_auc": average_precision_score(y, prob), "roc_auc": roc_auc_score(y, prob),
            "brier": brier_score_loss(y, prob), "ece": ece(y, prob), "base_rate": y.mean(),
            "recall_top10": r10, "precision_top10": p10, "recall_top25": r25, "precision_top25": p25}


def by_week(df, prob) -> pd.DataFrame:
    rows = []
    for w, g in df.assign(p=prob).groupby("week"):
        w = int(w)
        y, p = g["at_risk"].to_numpy(int), g["p"].to_numpy()
        r10, p10 = top_share(g, p, 0.10)
        r25, _ = top_share(g, p, 0.25)
        rows.append({"week": w, "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
                     "recall_top10": r10, "precision_top10": p10, "recall_top25": r25})
    return pd.DataFrame(rows).set_index("week")


def by_cause(df, band, weeks=(6, 8)) -> pd.DataFrame:
    """Per hidden cause (synthetic answer key): share of at-risk enrolments flagged High/Medium in given weeks,
    and share detected within 2 weeks of the cause's onset (fairer for causes that start mid-term)."""
    d = df.assign(flag=np.isin(band, ["High", "Medium"]))
    out = {}
    for w in weeks:
        g = d[d["week"] == w]
        col = g[g["at_risk"]].groupby("primary_cause")["flag"].mean()
        col["(not at risk: flag rate)"] = g.loc[~g["at_risk"], "flag"].mean()
        out[f"week {w}"] = col
    risky = d[d["at_risk"] & d["onset_week"].notna() & (d["onset_week"] <= 13)]
    in_window = risky[(risky["week"] >= risky["onset_week"]) & (risky["week"] <= risky["onset_week"] + 2)]
    out["within 2 wks of onset"] = in_window.groupby(["primary_cause", "student_key", "section_id"])["flag"].any(
        ).groupby("primary_cause").mean()
    n = d[(d["week"] == weeks[0]) & d["at_risk"]].groupby("primary_cause").size()
    t = pd.DataFrame(out).assign(at_risk_enrolments=n)
    t.index.name = "primary_cause"
    return t.round(3)


def brief_example(df, band) -> dict:
    """At-risk time-management enrolments (the brief's example): flagged before the week-8 midterm?

    Headline = flagged in week 7, the last snapshot before the midterm. Flagging at least once in weeks 1-7
    is also reported but is generous: early weeks carry little signal and more false alarms."""
    d = df.assign(flag=np.isin(band, ["High", "Medium"]))
    tm = d[(d["primary_cause"] == "time_management") & d["at_risk"]]
    wk = tm.pivot_table(index=["student_key", "section_id"], columns="week", values="flag", aggfunc="first")
    before = wk[[w for w in wk.columns if w < MIDTERM_WEEK]]
    return {"enrolments": int(len(wk)), "flagged_week7": float(wk[7].mean()),
            "flagged_weeks_6_and_7": float((wk[6] & wk[7]).mean()),
            "flagged_any_week_before_midterm": float(before.any(axis=1).mean()),
            "false_alarm_rate_week7": float(d.loc[(d["week"] == 7) & ~d["at_risk"], "flag"].mean())}


def mark_metrics(df, q) -> dict:
    d = df.assign(lo=q[:, 0], med=q[:, 1], hi=q[:, 2])
    d = d[d["final_mark"].notna()]
    err = (d["med"] - d["final_mark"]).abs()
    cover = (d["final_mark"] >= d["lo"]) & (d["final_mark"] <= d["hi"])
    wk = d.assign(err=err, cover=cover).groupby("week")[["err", "cover"]].mean()
    return {"mae": float(err.mean()), "coverage_80": float(cover.mean()),
            "mae_by_week": {int(w): round(float(v), 2) for w, v in wk["err"].items() if w in REPORT_WEEKS},
            "coverage_by_week": {int(w): round(float(v), 3) for w, v in wk["cover"].items() if w in REPORT_WEEKS}}


def calibration_table(y, p, bins=10) -> pd.DataFrame:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    t = pd.DataFrame({"bin": idx, "y": y, "p": p}).groupby("bin").agg(predicted=("p", "mean"),
                                                                    observed=("y", "mean"), n=("y", "size"))
    return t


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def figures(test, probs: dict[str, np.ndarray], week_tables: dict[str, pd.DataFrame], outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    y = test["at_risk"].to_numpy(int)
    paths = {}

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, p in probs.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ax[0].plot(rc, pr, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    ax[0].axhline(y.mean(), c="grey", ls=":", label=f"base rate {y.mean():.2f}")
    ax[0].set(xlabel="recall", ylabel="precision", title="Precision-recall, test term (weeks 1-15)")
    ax[0].legend()
    for name, p in probs.items():
        t = calibration_table(y, p)
        ax[1].plot(t["predicted"], t["observed"], marker="o", label=name)
    ax[1].plot([0, 1], [0, 1], c="grey", ls=":")
    ax[1].set(xlabel="predicted probability", ylabel="observed at-risk rate", title="Calibration, test term")
    ax[1].legend()
    plt.tight_layout()
    paths["pr_calibration"] = outdir / "pr_calibration.png"
    fig.savefig(paths["pr_calibration"], dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, t in week_tables.items():
        ax[0].plot(t.index, t["pr_auc"], marker=".", label=name)
        ax[1].plot(t.index, t["recall_top25"], marker=".", label=name)
    ax[0].set(xlabel="week", ylabel="PR-AUC", title="Detection by week")
    ax[1].set(xlabel="week", ylabel="recall", title="Recall when top 25% are flagged")
    for a in ax:
        a.axvline(MIDTERM_WEEK, c="grey", ls=":")
        a.legend()
    plt.tight_layout()
    paths["by_week"] = outdir / "by_week.png"
    fig.savefig(paths["by_week"], dpi=100)
    plt.close(fig)
    return paths


def importance_figure(model, features, outdir: Path) -> Path:
    gain = pd.Series(model.get_booster().get_score(importance_type="gain")).reindex(features).fillna(0)
    top = gain.sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(top.index, top.to_numpy())
    ax.set(title="XGBoost feature importance (gain), top 15")
    plt.tight_layout()
    path = outdir / "importance.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def fmt_table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) and not np.isnan(v) else ("" if v is None or
                 (isinstance(v, float) and np.isnan(v)) else str(v)) for v in row]
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
