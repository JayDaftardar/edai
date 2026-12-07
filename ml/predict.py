"""Weekly batch scoring: features.weekly_snapshot -> ml.predictions.

Usage:
    python -m ml.predict                          # latest model, every term, every week
    python -m ml.predict --terms 2028-T1 --weeks 6
    python -m ml.predict --version v20261031-1200
Re-running replaces that model version's predictions for the selected terms/weeks.
"""

from __future__ import annotations

import argparse

import joblib
import pandas as pd
import psycopg

from config import settings
from etl.load_synthetic import copy_frame
from features.build_features import query_df
from ml.cluster_profiles import space
from ml.data import load_dataset
from ml.explain import contributions, explain, write_explanations
from ml.train import ARTIFACTS


def latest_version() -> str:
    return (ARTIFACTS / "LATEST").read_text().strip()


def predict(conn, version: str, terms: list[str], weeks: list[int], explain_reasons: bool = True) -> pd.DataFrame:
    risk = joblib.load(ARTIFACTS / version / "classifier.joblib")
    marks = joblib.load(ARTIFACTS / version / "regressor.joblib")
    df = load_dataset(conn, terms, weeks, labels=False)
    if df.empty:
        return df
    prob = risk.prob(df)
    q = marks.predict(df)
    out = df[["student_key", "section_id", "term"]].assign(
        week=df["week"].astype(int),
        prob=prob.round(4), band=risk.band(prob), projected_mark=q[:, 1].round(1), pi_low=q[:, 0].round(1),
        pi_high=q[:, 2].round(1), model_version=version)
    # explanations and profiles go with them (ON DELETE CASCADE); teacher feedback is kept (SET NULL)
    conn.execute("DELETE FROM ml.predictions WHERE model_version = %s AND term = ANY(%s) AND week = ANY(%s)",
                 [version, terms, weeks])
    copy_frame(conn, "ml.predictions", out)
    if not explain_reasons:
        return out
    ids = query_df(conn, "SELECT prediction_id, student_key, section_id, week FROM ml.predictions"
                         " WHERE model_version = %s AND term = ANY(%s) AND week = ANY(%s)", [version, terms, weeks])
    pid = out.merge(ids, on=["student_key", "section_id", "week"], how="left")["prediction_id"].to_numpy()
    df = df.reset_index(drop=True)
    contrib = contributions(risk, df)
    out.attrs["explanations"] = write_explanations(conn, explain(df, contrib), pid)

    profile_file = ARTIFACTS / version / "profiles.joblib"
    if profile_file.exists():  # fitted by `python -m ml.cluster_profiles`
        flag = out["band"].to_numpy() != "Low"
        profile, confidence = joblib.load(profile_file).assign(space(df[flag], contrib[flag]))
        copy_frame(conn, "ml.profiles", pd.DataFrame({"prediction_id": pid[flag], "profile": profile,
                                                       "confidence": confidence.round(3)}))
        out.attrs["profiles"] = int(flag.sum())
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=None)
    ap.add_argument("--terms", nargs="*")
    ap.add_argument("--weeks", nargs="*", type=int, default=list(range(1, 17)))
    ap.add_argument("--no-explain", action="store_true", help="skip writing ml.explanations")
    ap.add_argument("--no-fairness", action="store_true", help="skip the fairness audit of the new predictions")
    a = ap.parse_args(argv)
    version = a.version or latest_version()
    with psycopg.connect(settings.conninfo()) as conn:
        terms = a.terms or [t for (t,) in conn.execute("SELECT term FROM core.terms ORDER BY start_date")]
        out = predict(conn, version, terms, a.weeks, explain_reasons=not a.no_explain)
        conn.commit()
    print(f"ml.predictions: {len(out):,} rows for {terms}, model {version}; "
          f"ml.explanations: {out.attrs.get('explanations', 0):,} reasons; "
          f"ml.profiles: {out.attrs.get('profiles', 0):,}")
    if len(out):
        print(out.groupby(["term", "band"]).size().unstack(fill_value=0))
    if len(out) and not a.no_fairness:  # weekly (and after every retrain): see ml/fairness.py
        from ml.fairness import monitor_all

        monitor_all(terms, version)


if __name__ == "__main__":
    main()
