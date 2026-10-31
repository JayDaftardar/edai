"""Risk profiles: cluster flagged students by *why* they are flagged and how their behaviour is changing.

Space (per flagged prediction): SHAP risk from marks, from engagement (attendance, activity, missed
assessments) and from work habits (lateness, outstanding work), plus attendance trend, log inactivity
days and log consecutive absences. K-means with 4 clusters, fitted on the training term's flagged weeks.
Clusters are named by inspecting their centroids with fixed rules (no answer key): each of the four
profile names goes to the centroid that fits it best (one-to-one matching).

Usage:
    python -m ml.cluster_profiles            # fit for the latest model, evaluate on the test term,
                                             # write docs/profiles.md; then `python tasks.py predict`
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from config import ROOT
from features.build_features import FEATURES
from ml.explain import ReasonConfig

PROFILES = ["Content struggle", "Time management", "Disengaging", "Sudden drop"]
DESCRIPTIONS = {
    "Content struggle": "Marks are the main concern; attendance and work habits look ordinary",
    "Time management": "Work arrives late or not at all, while attendance holds up",
    "Disengaging": "Attendance, online activity and assessment participation are slipping",
    "Sudden drop": "A sharp recent break: long online inactivity and a run of missed classes",
}
SPACE = ["marks", "engagement", "work", "att_trend", "inactive", "absences"]
FACTOR_GROUPS = {"marks": ["score_level", "score_trend"],
                 "engagement": ["attendance", "activity", "missed_assessments"],
                 "work": ["lateness", "missing_work"]}
MIN_WEEK = 4  # fit on weeks with enough history to show behaviour
# Synthetic answer key -> profile, for evaluation only ("none" = generally low attainment -> marks).
CAUSE_PROFILE = {"content": "Content struggle", "none": "Content struggle", "time_management": "Time management",
                 "disengagement": "Disengaging", "shock": "Sudden drop"}


def space(df: pd.DataFrame, contrib: np.ndarray, cfg: ReasonConfig | None = None) -> pd.DataFrame:
    cfg = cfg or ReasonConfig.load()

    def risk_from(group):
        cols = [FEATURES.index(f) for fac in FACTOR_GROUPS[group] for f in cfg.factors[fac]]
        return contrib[:, cols].sum(1)

    return pd.DataFrame({
        "marks": risk_from("marks"), "engagement": risk_from("engagement"), "work": risk_from("work"),
        "att_trend": df["att_slope_4w"].fillna(0).to_numpy(),
        "inactive": np.log1p(df["inactivity_days"].to_numpy()),
        "absences": np.log1p(df["consec_absences"].to_numpy()),
    })


def name_fit(c: pd.Series) -> list[float]:
    """How well a centroid (in standardised units) fits each profile, in PROFILES order."""
    return [c.marks - c.engagement - c.work,     # content struggle: marks only
            c.work - c.engagement,               # time management: work habits, engagement intact
            c.engagement - c.inactive,           # disengaging: engagement slipping, not yet a hard stop
            c.inactive + c.absences]             # sudden drop: long inactivity, run of absences


@dataclass
class ProfileModel:
    scaler: StandardScaler
    kmeans: KMeans
    names: list[str]

    def assign(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Profile name and confidence (soft assignment from distances) for each row."""
        Z = self.scaler.transform(X[SPACE])
        d2 = ((Z[:, None, :] - self.kmeans.cluster_centers_[None, :, :]) ** 2).sum(-1)
        w = np.exp(-(d2 - d2.min(1, keepdims=True)) / 2)
        p = w / w.sum(1, keepdims=True)
        k = p.argmax(1)
        return np.array(self.names, dtype=object)[k], p.max(1)


def fit(X: pd.DataFrame, k: int = 4, seed: int = 0) -> ProfileModel:
    scaler = StandardScaler().fit(X[SPACE])
    km = KMeans(k, n_init=10, random_state=seed).fit(scaler.transform(X[SPACE]))
    cents = pd.DataFrame(km.cluster_centers_, columns=SPACE)
    S = np.array([name_fit(cents.loc[i]) for i in range(k)])
    names = [PROFILES[int(np.argmax(S[i]))] for i in range(k)]
    for r, c in zip(*linear_sum_assignment(-S), strict=True):  # every profile name is used once
        names[r] = PROFILES[c]
    return ProfileModel(scaler, km, names)


def flagged(risk, df: pd.DataFrame, min_week: int = 1) -> pd.DataFrame:
    band = risk.band(risk.prob(df))
    return df[(band != "Low") & (df["week"] >= min_week)].reset_index(drop=True)


def evaluate(df: pd.DataFrame, profile: np.ndarray, cluster: np.ndarray) -> dict:
    cause = df["primary_cause"].fillna("none")
    target = cause.map(CAUSE_PROFILE).to_numpy()
    known = cause.isin(["content", "time_management", "disengagement", "shock"]).to_numpy()
    ct = pd.crosstab(pd.Series(profile, name="profile"), pd.Series(cause.to_numpy(), name="true cause"))
    return {
        "rows": int(len(df)), "ari": float(adjusted_rand_score(cause, cluster)),
        "purity": float(ct.max(axis=1).sum() / ct.to_numpy().sum()),
        "match_known": float((profile[known] == target[known]).mean()),
        "match_by_cause": pd.Series(profile[known] == target[known]).groupby(cause[known].to_numpy()).mean(),
        "crosstab": ct,
    }


def main(argv=None) -> None:
    import psycopg

    from config import settings
    from ml.data import load_dataset
    from ml.evaluate import fmt_table
    from ml.explain import contributions
    from ml.predict import latest_version
    from ml.terms import load_terms

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version")
    a = ap.parse_args(argv)
    version = a.version or latest_version()
    art = ROOT / "ml" / "artifacts" / version
    risk = joblib.load(art / "classifier.joblib")
    terms = load_terms()
    with psycopg.connect(settings.conninfo()) as conn:
        train = flagged(risk, load_dataset(conn, [terms["train"]["term"]]), MIN_WEEK)
        test = flagged(risk, load_dataset(conn, [terms["test"]["term"]]), MIN_WEEK)
    from ml import cluster_profiles as cp  # pickle the class under its importable name, not __main__

    cfg = ReasonConfig.load()
    model = cp.fit(cp.space(train, contributions(risk, train), cfg))
    joblib.dump(model, art / "profiles.joblib")

    Xte = space(test, contributions(risk, test), cfg)
    prof, conf = model.assign(Xte)
    cluster = model.kmeans.predict(model.scaler.transform(Xte[SPACE]))
    ev = evaluate(test, prof, cluster)
    cents = pd.DataFrame(model.scaler.inverse_transform(model.kmeans.cluster_centers_), columns=SPACE)
    cents.insert(0, "profile", model.names)
    cents["inactive_days"] = np.expm1(cents.pop("inactive"))
    cents["consec_absences"] = np.expm1(cents.pop("absences"))
    cents = cents.set_index("profile").round(2)
    by_cause = ev["match_by_cause"].round(3).to_frame("profile matches cause")
    by_cause.index.name = "true cause"
    ct = ev["crosstab"]
    ct.index.name = "profile"
    share = pd.Series(prof).value_counts(normalize=True).round(3).rename("share of flagged")
    share.index.name = "profile"
    doc = f"""# Risk profiles: {version}

Generated by `python -m ml.cluster_profiles`. Fitted on flagged (High/Medium) weeks {MIN_WEEK}+ of the training
term ({terms['train']['term']}); evaluated on the test term ({terms['test']['term']}, {ev['rows']:,} flagged
enrolment-weeks).

## Method

Each flagged prediction is placed in a small space describing *why* it is flagged and *how behaviour is
changing*: the SHAP risk coming from marks, from engagement (attendance, online activity, missed assessments)
and from work habits (lateness, outstanding work), plus the 4-week attendance trend, days since last online
activity and the current run of absences. K-means (k = 4) clusters the training term. Clusters are named from
their centroids by fixed rules, one name each (no answer key involved):

| Profile | Meaning |
|---|---|
{chr(10).join(f"| {p} | {DESCRIPTIONS[p]} |" for p in PROFILES)}

Centroids (original units; SHAP columns in log-odds):

{fmt_table(cents, "{:.2f}")}

## Validation against the synthetic answer key

- **Profile matches the true cause: {ev['match_known']:.1%}** of flagged enrolment-weeks with a known cause
  (4 profiles, so chance is about 25%).
- Adjusted Rand index {ev['ari']:.3f}, purity {ev['purity']:.3f} (all flagged rows, including students with no
  specific cause).

{fmt_table(by_cause)}

{fmt_table(ct, "{:.0f}")}

{fmt_table(share.to_frame())}

## How to read this

Profiles are a **hint for choosing a first action**, not a diagnosis. Content struggle and time management
are recognised well. Disengagement and sudden shocks look alike in the data (both show falling attendance and
activity), so those two are often confused. Students with no specific cause (generally low attainment) mostly
fall under Content struggle. The playbook therefore ranks suggestions mainly by the student's own top
reasons (which name the true cause far more often; see [explainability.md](explainability.md)) and uses the
profile as a secondary signal.
"""
    (ROOT / "docs" / "profiles.md").write_text(doc, encoding="utf-8")
    print(f"saved {art / 'profiles.joblib'}; names {model.names}")
    print(f"profile matches true cause: {ev['match_known']:.1%}; ARI {ev['ari']:.3f}; purity {ev['purity']:.3f}")
    print(by_cause)
    print("wrote docs/profiles.md; run `python tasks.py predict` to store profiles")


if __name__ == "__main__":
    main()
