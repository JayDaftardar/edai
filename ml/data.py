"""Load modelling data: feature snapshots joined to labels (and the synthetic answer key for evaluation)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from features.build_features import FEATURES, query_df

TRAIN_WEEKS = list(range(1, 16))  # week 16 holds the final exam, so the outcome is effectively known


def load_dataset(conn, terms: list[str], weeks: list[int] | None = None, labels: bool = True) -> pd.DataFrame:
    weeks = weeks or TRAIN_WEEKS
    join = ("JOIN features.labels l USING (student_key, section_id)" if labels else
            "LEFT JOIN features.labels l USING (student_key, section_id)")
    df = query_df(conn, f"""
        SELECT f.*, l.at_risk, l.final_mark::float8 AS final_mark, l.result,
               t.archetype, t.primary_cause, t.onset_week
        FROM features.weekly_snapshot f
        {join}
        LEFT JOIN ml.synthetic_truth t USING (student_key, section_id)
        WHERE f.term = ANY(%s) AND f.week = ANY(%s)
        ORDER BY f.term, f.student_key, f.section_id, f.week""", [terms, weeks])
    df[FEATURES] = df[FEATURES].astype(float)
    df["at_risk"] = df["at_risk"].astype("boolean")
    return df


def X(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Model inputs; `features` selects a subset (e.g. a mitigated model without proxy features)."""
    return df[features or FEATURES]


def y(df: pd.DataFrame) -> np.ndarray:
    return df["at_risk"].to_numpy(dtype=int)


def split_by_student(df: pd.DataFrame, frac: float = 0.5, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one term into two halves with no student in both (all their subjects and weeks go together)."""
    students = np.sort(df["student_key"].unique())
    rng = np.random.default_rng(seed)
    first = set(rng.choice(students, int(len(students) * frac), replace=False))
    m = df["student_key"].isin(first)
    return df[m], df[~m]
