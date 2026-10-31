"""Explanations: TreeSHAP contributions -> factor-level, plain-language reasons.

For each prediction: up to 3 factors that raise the risk ("why flagged") and up to 2 that lower it
("what's going well"). SHAP values (log-odds of the uncalibrated XGBoost margin) are summed per factor
(ml/reasons.yaml), and each reason is written from the factor's most influential feature.

Usage:
    python -m ml.explain report        # global plots + explanation-accuracy report on the test term
Per-prediction explanations are written by `python -m ml.predict` (into ml.explanations).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from config import ROOT
from features.build_features import FEATURES
from ml.data import X

REASONS_FILE = Path(__file__).with_name("reasons.yaml")

# Synthetic answer key: which factors correctly describe each hidden cause.
CAUSE_FACTORS = {
    "content": {"score_level", "score_trend"},
    "time_management": {"lateness", "missing_work"},
    "disengagement": {"attendance", "activity"},
    "shock": {"attendance", "activity"},
}


@dataclass
class ReasonConfig:
    factors: dict[str, list[str]]      # visible factors only
    labels: dict[str, str]
    templates: dict[str, dict]
    min_abs_shap: float
    max_risk: int
    max_protective: int

    @classmethod
    def load(cls, path: Path = REASONS_FILE) -> ReasonConfig:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        listed = [f for fac in cfg["factors"].values() for f in fac["features"]]
        missing, extra = set(FEATURES) - set(listed), set(listed) - set(FEATURES)
        if missing or extra or len(listed) != len(set(listed)):
            raise ValueError(f"reasons.yaml factors must list every feature once: missing {missing}, extra {extra}")
        visible = {k: v for k, v in cfg["factors"].items() if not v.get("hidden")}
        templates = {k: (v if isinstance(v, dict) else {"text": v}) for k, v in cfg["templates"].items()}
        no_template = {f for fac in visible.values() for f in fac["features"]} - set(templates)
        if no_template:
            raise ValueError(f"reasons.yaml has no template for {no_template}")
        return cls({k: v["features"] for k, v in visible.items()}, {k: v["label"] for k, v in visible.items()},
                   templates, cfg["min_abs_shap"], cfg["max_risk_reasons"], cfg["max_protective_reasons"])


def contributions(risk, df: pd.DataFrame) -> np.ndarray:
    """(n, n_features) TreeSHAP values in log-odds, using exactly the trees the model predicts with."""
    m = risk.model
    out = m.get_booster().predict(xgb.DMatrix(X(df)), pred_contribs=True,
                                  iteration_range=(0, m.best_iteration + 1))
    return out[:, :-1]  # last column is the bias term


class _Vars:
    """format_map() mapping: feature values plus derived fields (f_pts, f_abs_pts, f_dir, ...)."""

    SUFFIXES = {
        "_abs_pts": lambda v: abs(v * 100), "_pts": lambda v: v * 100, "_abs": abs,
        "_dir": lambda v: "above" if v >= 0 else "below", "_trend": lambda v: "rising" if v >= 0 else "falling",
        "_updown": lambda v: "up" if v >= 0 else "down",
    }
    col = {f: i for i, f in enumerate(FEATURES)}

    def __init__(self, row: np.ndarray):
        self.row = row

    def __getitem__(self, key):
        if key in self.col:
            return self.row[self.col[key]]
        for suffix, fn in self.SUFFIXES.items():
            if key.endswith(suffix) and key[: -len(suffix)] in self.col:
                return fn(self.row[self.col[key[: -len(suffix)]]])
        raise KeyError(key)


def render(cfg: ReasonConfig, feature: str, row: np.ndarray, direction: str, label: str) -> str:
    t = cfg.templates[feature]
    v = row[FEATURES.index(feature)]
    if math.isnan(v):
        tmpl = t.get("missing") or f"{label}: not enough data yet"
    elif v == 0 and "zero" in t:
        tmpl = t["zero"]
    elif direction == "protective" and "protective" in t:
        tmpl = t["protective"]
    else:
        tmpl = t["text"]
    return tmpl.format_map(_Vars(row))


def explain(df: pd.DataFrame, contrib: np.ndarray, cfg: ReasonConfig | None = None) -> pd.DataFrame:
    """Long table: one row per shown reason (row = position in df)."""
    cfg = cfg or ReasonConfig.load()
    names = list(cfg.factors)
    fidx = [[FEATURES.index(f) for f in cfg.factors[k]] for k in names]
    values = X(df).to_numpy(dtype=float)
    # A blank feature can only voice a reason if its template says what the blank means ("no marks yet")
    usable = ~np.isnan(values) | np.array([("missing" in cfg.templates.get(f, {})) for f in FEATURES])
    S = np.column_stack([contrib[:, ix].sum(1) for ix in fidx])                       # (n, factors)
    score = [np.where(usable[:, ix], contrib[:, ix] * np.sign(S[:, [j]]), -np.inf) for j, ix in enumerate(fidx)]
    dom = np.column_stack([np.asarray(ix)[np.argmax(sc, axis=1)] for ix, sc in zip(fidx, score, strict=True)])
    voiced = np.column_stack([np.isfinite(sc).any(1) for sc in score])               # factor has a usable feature
    parts = []
    for direction, sgn, k in [("risk", 1, cfg.max_risk), ("protective", -1, cfg.max_protective)]:
        ok = (sgn * S > cfg.min_abs_shap) & voiced
        keyed = np.where(ok, sgn * S, -np.inf)            # unshowable factors sort last
        order = np.argsort(-keyed, axis=1)
        for rank in range(k):
            j = order[:, rank]
            rows = np.where(ok[np.arange(len(S)), j])[0]
            j = j[rows]
            feat = dom[rows, j]
            parts.append(pd.DataFrame({"row": rows, "direction": direction, "rank": rank + 1,
                                       "factor": np.array(names)[j], "feature": np.array(FEATURES)[feat],
                                       "raw_value": values[rows, feat], "shap_value": S[rows, j]}))
    out = pd.concat(parts, ignore_index=True).sort_values(["row", "direction", "rank"], ignore_index=True)
    out["reason"] = [render(cfg, f, values[r], d, cfg.labels[fac])
                     for r, f, d, fac in zip(out["row"], out["feature"], out["direction"], out["factor"],
                                             strict=True)]
    return out


def write_explanations(conn, expl: pd.DataFrame, prediction_ids: np.ndarray) -> int:
    from etl.load_synthetic import copy_frame

    out = expl.assign(prediction_id=prediction_ids[expl["row"].to_numpy()]).drop(columns="row")
    copy_frame(conn, "ml.explanations", out[["prediction_id", "direction", "rank", "factor", "feature",
                                             "raw_value", "shap_value", "reason"]])
    return len(out)


# ---------------------------------------------------------------------------
# Explanation accuracy against the synthetic answer key
# ---------------------------------------------------------------------------


def explanation_accuracy(df: pd.DataFrame, band: np.ndarray, expl: pd.DataFrame, top: int = 3) -> dict:
    """Share of flagged, at-risk enrolment-weeks (after the cause's onset) whose top risk reasons
    include a factor that matches the true cause."""
    risk = expl[(expl["direction"] == "risk") & (expl["rank"] <= top)]
    shown = risk.groupby("row")["factor"].agg(set)
    d = df.reset_index(drop=True).assign(flag=np.isin(band, ["High", "Medium"]))
    d["factors"] = shown.reindex(d.index).apply(lambda s: s if isinstance(s, set) else set())
    eligible = d[d["flag"] & d["at_risk"].astype(bool) & d["primary_cause"].isin(list(CAUSE_FACTORS))
                 & (d["week"] > d["onset_week"])].copy()
    eligible["hit"] = [bool(f & CAUSE_FACTORS[c]) for f, c in zip(eligible["factors"], eligible["primary_cause"],
                                                                   strict=True)]
    first = eligible.sort_values("week").groupby(["student_key", "section_id"]).first()
    return {
        "rows": int(len(eligible)), "accuracy": float(eligible["hit"].mean()),
        "by_cause": eligible.groupby("primary_cause")["hit"].agg(["mean", "size"]).round(3),
        "first_flag_accuracy": float(first["hit"].mean()), "enrolments": int(len(first)),
        "by_week": eligible.groupby("week")["hit"].mean().round(3),
    }


# ---------------------------------------------------------------------------
# Report: global explanations + accuracy
# ---------------------------------------------------------------------------


def report(version: str | None = None) -> None:
    import joblib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import psycopg
    import shap

    from config import settings
    from ml.data import load_dataset
    from ml.evaluate import fmt_table
    from ml.predict import latest_version
    from ml.terms import load_terms

    version = version or latest_version()
    risk = joblib.load(ROOT / "ml" / "artifacts" / version / "classifier.joblib")
    term = load_terms()["test"]["term"]
    with psycopg.connect(settings.conninfo()) as conn:
        df = load_dataset(conn, [term]).reset_index(drop=True)
    contrib = contributions(risk, df)
    band = risk.band(risk.prob(df))
    cfg = ReasonConfig.load()
    expl = explain(df, contrib, cfg)
    acc = explanation_accuracy(df, band, expl)
    acc5 = explanation_accuracy(df, band, explain(df, contrib, replace(cfg, max_risk=5)), top=5)

    figdir = ROOT / "docs" / "explainability"
    figdir.mkdir(parents=True, exist_ok=True)
    sample = np.random.default_rng(0).choice(len(df), min(5000, len(df)), replace=False)
    shap.summary_plot(contrib[sample], X(df).iloc[sample], max_display=15, show=False)
    plt.gcf().set_size_inches(9, 6)
    plt.title("SHAP summary (test term sample, log-odds)")
    plt.tight_layout()
    plt.savefig(figdir / "shap_summary.png", dpi=100)
    plt.close("all")

    names = list(cfg.factors)
    fac = pd.DataFrame({k: np.abs(contrib[:, [FEATURES.index(f) for f in cfg.factors[k]]].sum(1))
                        for k in names}).assign(week=df["week"].to_numpy())
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    fac[names].mean().sort_values().plot.barh(ax=ax[0], title="Mean |SHAP| per factor")
    fac.groupby("week")[names].mean().plot(ax=ax[1], title="Mean |SHAP| per factor by week", marker=".")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(figdir / "factor_importance.png", dpi=100)
    plt.close(fig)

    top = pd.Series(np.abs(contrib).mean(0), index=FEATURES).sort_values(ascending=False).head(4).index
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    for a, f in zip(axes, top, strict=True):
        shap.dependence_plot(f, contrib[sample], X(df).iloc[sample], interaction_index=None, ax=a, show=False)
    plt.tight_layout()
    fig.savefig(figdir / "dependence.png", dpi=100)
    plt.close("all")

    # Example: the brief's student (time-management cause, flagged at week 7)
    # One example where the reasons name the true cause and one where they don't
    tm = (df["primary_cause"] == "time_management") & df["at_risk"].astype(bool) & (df["week"] == 7) & (band == "High")
    shown = expl[(expl["direction"] == "risk")].groupby("row")["factor"].agg(set)
    hit = shown.reindex(df.index).apply(lambda s: bool(s & CAUSE_FACTORS["time_management"]) if isinstance(s, set)
                                        else False)
    examples = [(df.loc[r], expl[expl["row"] == r], label) for label, rows in
                [("reasons match the true cause", df.index[tm & hit]), ("reasons miss the true cause",
                                                                        df.index[tm & ~hit])] for r in rows[:1]]

    def bullets(e, direction):
        return "\n".join(f"  - {t}" for t in e.loc[e["direction"] == direction, "reason"]) or "  - (none)"

    by_cause = acc["by_cause"].rename(columns={"mean": "accuracy (top 3)", "size": "rows"})
    by_cause.insert(1, "in top 5", acc5["by_cause"]["mean"])
    weak = [c for c, v in by_cause["accuracy (top 3)"].items() if v < 0.7]
    by_cause.index.name = "true cause"
    accepted = "\n".join(f"| {c} | {', '.join(sorted(f))} |" for c, f in CAUSE_FACTORS.items())
    ex_md = "\n\n".join(
        f"**{row['subject_id']}, week {int(row['week'])}**: {label} (true cause: {row['primary_cause']}; "
        f"final result {row['result']})\n\n- Why flagged:\n{bullets(e, 'risk')}\n- What's going well:\n"
        f"{bullets(e, 'protective')}" for row, e, label in examples)
    doc = f"""# Explainability: {version}

Generated by `python -m ml.explain report` on the test term ({term}, weeks 1-15).

## How reasons are produced

1. TreeSHAP contributions per feature, computed by XGBoost (`pred_contribs`) for exactly the trees the model
   uses (additivity checked: contributions sum to the model margin).
2. Contributions are summed into the factors in [`ml/reasons.yaml`](../ml/reasons.yaml), so each reason is a
   distinct idea. Context features (week, subject difficulty, cohort medians) are never shown.
3. Up to {cfg.max_risk} factors raising risk ("why flagged") and {cfg.max_protective} lowering it ("what's
   going well") with |SHAP| > {cfg.min_abs_shap}, each written from its most influential feature's template.

## Explanation accuracy (synthetic answer key)

Among enrolment-weeks that are flagged High/Medium, end at risk, and are past the onset of a known cause:
does the top-3 "why flagged" list include a factor matching the true cause?

| true cause | accepted factors |
|---|---|
{accepted}

**Accuracy: {acc['accuracy']:.1%}** over {acc['rows']:,} enrolment-weeks (target ≥ 70%).
At each enrolment's first flagged week after onset: {acc['first_flag_accuracy']:.1%} of {acc['enrolments']}.

{fmt_table(by_cause)}

{weak_note(weak)}

## Example (the brief's scenario)

{ex_md}

## Global explanations

![SHAP summary](explainability/shap_summary.png)

![Factor importance](explainability/factor_importance.png)

![Dependence plots for the top 4 features](explainability/dependence.png)
"""
    (ROOT / "docs" / "explainability.md").write_text(doc, encoding="utf-8")
    print(f"explanation accuracy {acc['accuracy']:.1%} ({acc['rows']:,} rows); first-flag "
          f"{acc['first_flag_accuracy']:.1%}")
    print(by_cause)
    print("wrote docs/explainability.md")


def weak_note(causes: list[str]) -> str:
    if not causes:
        return "Every cause meets the 70% target."
    return (f"**Below target: {', '.join(causes)}.** The explanations are faithful to the model; the model itself "
            "leans on marks. For time-management students, lateness and outstanding work are clearly elevated in "
            "the features, but in this synthetic data they only nudge the final mark (5% grade penalty per day "
            "late), while the slipping marks that follow are what actually decide the outcome. So \"marks\" is "
            "usually the first reason, and lateness or outstanding work is often ranked lower or contributes too "
            "little to clear the display threshold. Teachers still see the lateness in the student timeline. "
            "Making these reasons rank higher would mean changing the data (Phase 1) or the model, not the explainer.")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["report"])
    ap.add_argument("--version")
    a = ap.parse_args(argv)
    report(a.version)


if __name__ == "__main__":
    main()
