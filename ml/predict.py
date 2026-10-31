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
    conn.execute("DELETE FROM ml.predictions WHERE model_version = %s AND term = ANY(%s) AND week = ANY(%s)",
                 [version, terms, weeks])  # explanations go with them (ON DELETE CASCADE)
    copy_frame(conn, "ml.predictions", out)
    if explain_reasons:
        ids = query_df(conn, "SELECT prediction_id, student_key, section_id, week FROM ml.predictions"
                             " WHERE model_version = %s AND term = ANY(%s) AND week = ANY(%s)", [version, terms, weeks])
        pid = out.merge(ids, on=["student_key", "section_id", "week"], how="left")["prediction_id"].to_numpy()
        expl = explain(df.reset_index(drop=True), contributions(risk, df))
        out.attrs["explanations"] = write_explanations(conn, expl, pid)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=None)
    ap.add_argument("--terms", nargs="*")
    ap.add_argument("--weeks", nargs="*", type=int, default=list(range(1, 17)))
    ap.add_argument("--no-explain", action="store_true", help="skip writing ml.explanations")
    a = ap.parse_args(argv)
    version = a.version or latest_version()
    with psycopg.connect(settings.conninfo()) as conn:
        terms = a.terms or [t for (t,) in conn.execute("SELECT term FROM core.terms ORDER BY start_date")]
        out = predict(conn, version, terms, a.weeks, explain_reasons=not a.no_explain)
        conn.commit()
    print(f"ml.predictions: {len(out):,} rows for {terms}, model {version}; "
          f"ml.explanations: {out.attrs.get('explanations', 0):,} reasons")
    if len(out):
        print(out.groupby(["term", "band"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
