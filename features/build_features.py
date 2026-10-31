"""Feature pipeline: one row per (student, section, term week) using only what is known by the end of that week.

Reads weekly aggregates from features/build_weekly.sql plus event-level attendance, assessment and
submission data, computes slopes / streaks / z-scores / cohort context on (enrolment x week) arrays,
and writes `features.weekly_snapshot` and `features.labels`.

Week k covers days [start + 7(k-1), start + 7k); its cutoff is local midnight at start + 7k.
Final submission `status` is never read: lateness and missing work are derived from timestamps vs
the cutoff, because whether an overdue assignment ends up "late" or "missing" is only known later.

Usage:
    python -m features.build_features                 # every term in core.terms
    python -m features.build_features --terms 2026-T1
"""

from __future__ import annotations

import argparse
import time
from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql

from config import settings

WEEKLY_SQL = (Path(__file__).parent / "build_weekly.sql").read_text(encoding="utf-8")
ID_COLS = ["student_key", "section_id", "subject_id", "term", "week"]
DECLINE_SLOPE = -0.02  # score fraction per week; "declining" for the cross-subject count

# Model inputs, grouped as in docs/data_dictionary.md. Demographics are never features.
FEATURE_GROUPS = {
    "attendance": ["att_rate_4w", "att_rate_cum", "att_slope_4w", "att_gap_section", "consec_absences",
                   "att_unrecorded_share"],
    "assessments": ["score_mean", "score_latest", "score_slope_4w", "score_vs_baseline", "score_z_mean",
                    "score_vs_subject", "assessments_taken", "assessments_missed"],
    "assignments": ["n_due", "completion_rate", "n_late", "mean_days_late", "n_missing", "overdue_days_max",
                    "lateness_slope", "grade_mean"],
    "activity": ["clicks_wk", "clicks_4w_mean", "clicks_slope_4w", "clicks_drop", "inactivity_days",
                 "minutes_wk", "active_days_wk"],
    "cross_subject": ["n_subjects_declining", "att_rate_all_subjects", "n_missing_all_subjects"],
    "context": ["week", "subject_difficulty", "subject_week_median_pct", "subject_median_score"],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


# ---------------------------------------------------------------------------
# Array helpers (E enrolments x W weeks)
# ---------------------------------------------------------------------------


def div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)


def rolling_slope(y: np.ndarray, window: int = 4, min_points: int = 2) -> np.ndarray:
    """OLS slope of y on week over the trailing `window` weeks, ignoring NaN; NaN if too few points."""
    W = y.shape[1]
    x = np.broadcast_to(np.arange(1, W + 1, dtype=float), y.shape)
    m = ~np.isnan(y)

    def rsum(a):
        c = np.cumsum(np.where(m, a, 0.0), axis=1)
        out = c.copy()
        out[:, window:] -= c[:, :-window]
        return out

    n, sx, sy, sxy, sxx = rsum(np.ones_like(y)), rsum(x), rsum(y), rsum(x * y), rsum(x * x)
    den = n * sxx - sx**2
    return np.where((n >= min_points) & (den > 0), div(n * sxy - sx * sy, den), np.nan)


def ffill(a: np.ndarray) -> np.ndarray:
    return pd.DataFrame(a).ffill(axis=1).to_numpy()


def query_df(conn, query, params=None) -> pd.DataFrame:
    cur = conn.execute(query, params)
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def local_tz() -> timezone:
    s = settings.institution_utc_offset
    hh, mm = s.lstrip("+-").split(":")
    return timezone((-1 if s.startswith("-") else 1) * timedelta(hours=int(hh), minutes=int(mm)))


# ---------------------------------------------------------------------------
# Per-term computation
# ---------------------------------------------------------------------------


def _term_features(conn, term: str, b: pd.DataFrame) -> pd.DataFrame:
    W = int(b["week"].max())
    E = len(b) // W
    keys = b.iloc[::W][["student_key", "section_id", "subject_id"]].reset_index(drop=True)
    enrol_ix = pd.MultiIndex.from_frame(keys[["student_key", "section_id"]])
    start = pd.Timestamp(b["start_date"].iloc[0])
    weeks = np.broadcast_to(np.arange(1, W + 1, dtype=float), (E, W))

    def A(col):
        return b[col].to_numpy(dtype=float).reshape(E, W)

    f: dict[str, np.ndarray] = {}

    # --- attendance ---
    att_wk = div(A("attended_wk"), A("recorded_wk"))
    f["att_rate_4w"] = div(A("attended_4w"), A("recorded_4w"))
    f["att_rate_cum"] = div(A("attended_cum"), A("recorded_cum"))
    f["att_slope_4w"] = rolling_slope(att_wk)
    f["att_unrecorded_share"] = 1 - div(A("recorded_cum"), A("held_cum"))

    ev = query_df(conn, """
        SELECT a.student_key, a.section_id, a.class_date, a.present
        FROM core.attendance a JOIN core.sections s USING (section_id)
        WHERE s.term = %s AND a.present IS NOT NULL
        ORDER BY a.student_key, a.section_id, a.class_date""", [term])
    streak = np.full((E, W), np.nan)
    if len(ev):
        e_i = enrol_ix.get_indexer(pd.MultiIndex.from_frame(ev[["student_key", "section_id"]]))
        present = ev["present"].to_numpy(bool)
        new = np.r_[True, e_i[1:] != e_i[:-1]]
        run = np.cumsum(present | new)                       # absences since the last attended class
        run_len = pd.Series(~present).groupby(run).cumsum().to_numpy()
        w_i = (pd.to_datetime(ev["class_date"]) - start).dt.days.to_numpy() // 7
        last = pd.DataFrame({"e": e_i, "w": w_i, "s": run_len}).groupby(["e", "w"])["s"].last()
        streak[last.index.get_level_values(0), last.index.get_level_values(1)] = last.to_numpy()
    f["consec_absences"] = np.nan_to_num(ffill(streak), nan=0.0)

    # --- assessments ---
    score_wk = div(A("pct_sum_wk"), A("scored_wk"))
    f["score_mean"] = div(A("pct_sum_cum"), A("scored_cum"))
    f["score_latest"] = ffill(score_wk)
    f["score_slope_4w"] = rolling_slope(score_wk)
    base_w = np.minimum(np.arange(W), 3)                       # baseline = own weeks 1-4
    baseline = div(A("pct_sum_cum")[:, base_w], A("scored_cum")[:, base_w])
    f["score_vs_baseline"] = div(A("pct_sum_4w"), A("scored_4w")) - baseline
    f["assessments_taken"] = A("taken_cum")
    f["assessments_missed"] = np.clip(A("assessments_held_cum") - A("taken_cum"), 0, None)

    sc = query_df(conn, """
        SELECT a.student_key, a.section_id, s.subject_id, a.assessment_id, a.week,
               (a.score / a.max_score)::float8 AS pct
        FROM core.assessments a JOIN core.sections s USING (section_id)
        WHERE s.term = %s AND a.score IS NOT NULL""", [term])
    zsum, zn = np.zeros((E, W)), np.zeros((E, W))
    if len(sc):
        g = sc.groupby(["subject_id", "assessment_id", "week"])["pct"]
        z = ((sc["pct"] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)
        e_i = enrol_ix.get_indexer(pd.MultiIndex.from_frame(sc[["student_key", "section_id"]]))
        np.add.at(zsum, (e_i, sc["week"].to_numpy() - 1), z.to_numpy())
        np.add.at(zn, (e_i, sc["week"].to_numpy() - 1), 1)
    f["score_z_mean"] = div(np.cumsum(zsum, 1), np.cumsum(zn, 1))

    # --- assignments: derived from timestamps vs each week's cutoff, never from final status ---
    sub = query_df(conn, """
        SELECT e.student_key, e.section_id, a.due_at, s2.submitted_at, s2.grade::float8 AS grade
        FROM core.enrolments e
        JOIN core.sections s USING (section_id)
        JOIN core.assignments a USING (section_id)
        LEFT JOIN core.submissions s2 ON s2.student_key = e.student_key AND s2.assignment_id = a.assignment_id
        WHERE s.term = %s""", [term])
    t0 = start.tz_localize(local_tz())
    hours = lambda col: (pd.to_datetime(sub[col], utc=True) - t0).dt.total_seconds().to_numpy() / 3600  # noqa: E731
    sub = sub.assign(due_h=hours("due_at"), sub_h=hours("submitted_at"),
                     e=enrol_ix.get_indexer(pd.MultiIndex.from_frame(sub[["student_key", "section_id"]])))
    sub = sub.sort_values(["e", "due_h"])
    sub["a"] = sub.groupby("e").cumcount()
    n_a = int(sub["a"].max()) + 1 if len(sub) else 1
    due, sub_h, grade = (np.full((E, n_a), np.nan) for _ in range(3))
    for arr, col in [(due, "due_h"), (sub_h, "sub_h"), (grade, "grade")]:
        arr[sub["e"].to_numpy(), sub["a"].to_numpy()] = sub[col].to_numpy()

    cut = (np.arange(1, W + 1) * 168.0)[None, None, :]
    d, s, gr = due[:, :, None], sub_h[:, :, None], grade[:, :, None]
    with np.errstate(invalid="ignore"):
        is_due, done = d < cut, s < cut
        late = done & is_due & (s > d)
        missing = is_due & ~done
        # days late (negative = early) of work actually submitted; outstanding work is in n_missing instead,
        # since "overdue so far" grows with an assignment's age and would swamp the trend
        lateness = np.where(done & is_due, (s - d) / 24, np.nan)
    f["n_due"] = is_due.sum(1).astype(float)
    f["completion_rate"] = div((done & is_due).sum(1), f["n_due"])
    f["n_late"] = late.sum(1).astype(float)
    f["mean_days_late"] = np.nan_to_num(div(np.where(late, (s - d) / 24, 0).sum(1), f["n_late"]))
    f["n_missing"] = missing.sum(1).astype(float)
    f["overdue_days_max"] = np.where(missing, (cut - d) / 24, 0).max(1)
    order = np.arange(n_a, dtype=float)[None, :, None]
    m = ~np.isnan(lateness)
    n = m.sum(1)
    sx = np.where(m, order, 0).sum(1)
    sy = np.where(m, lateness, 0).sum(1)
    sxy = np.where(m, order * np.nan_to_num(lateness), 0).sum(1)
    sxx = np.where(m, order**2, 0).sum(1)
    f["lateness_slope"] = np.where(n >= 2, div(n * sxy - sx * sy, n * sxx - sx**2), np.nan)
    g_ok = done & ~np.isnan(gr)
    f["grade_mean"] = div(np.where(g_ok, gr, 0).sum(1), g_ok.sum(1))

    # --- activity ---
    clicks = A("clicks_wk")
    f["clicks_wk"] = clicks
    f["clicks_4w_mean"] = A("clicks_4w") / np.minimum(weeks, 4)
    f["clicks_slope_4w"] = rolling_slope(np.log1p(clicks))
    early_w = np.minimum(np.arange(W), 2)                     # own baseline = weeks 1-3
    early = np.cumsum(clicks, 1)[:, early_w] / (early_w + 1)
    recent = (clicks + np.c_[clicks[:, :1], clicks[:, :-1]]) / 2  # mean of this and last week
    f["clicks_drop"] = div(recent, early) - 1
    last_day = (pd.to_datetime(b["last_active"]) - start).dt.days.to_numpy(dtype=float).reshape(E, W)
    end_day = weeks * 7 - 1
    f["inactivity_days"] = np.where(np.isnan(last_day), end_day + 1, end_day - last_day)
    f["minutes_wk"] = A("minutes_wk")
    f["active_days_wk"] = A("active_days_wk")

    out = pd.DataFrame({k: v.ravel() for k, v in f.items()})
    out["subject_week_score_wk"] = score_wk.ravel()
    ids = keys.loc[keys.index.repeat(W)].reset_index(drop=True)
    return pd.concat([ids.assign(term=term, week=np.tile(np.arange(1, W + 1), E)), out], axis=1)


def _cohort_context(df: pd.DataFrame, difficulty: pd.Series) -> pd.DataFrame:
    """Context relative to classmates in the same week (all known by the end of that week)."""
    sec = df.groupby(["section_id", "week"])
    subj = df.groupby(["subject_id", "term", "week"])
    stu = df.groupby(["student_key", "term", "week"])
    df["att_gap_section"] = df["att_rate_cum"] - sec["att_rate_cum"].transform("median")
    df["subject_median_score"] = subj["score_mean"].transform("median")
    df["score_vs_subject"] = df["score_mean"] - df["subject_median_score"]
    df["subject_week_median_pct"] = subj["subject_week_score_wk"].transform("median")
    df["n_subjects_declining"] = (df["score_slope_4w"] < DECLINE_SLOPE).groupby(
        [df["student_key"], df["term"], df["week"]]).transform("sum").astype(float)
    df["att_rate_all_subjects"] = stu["att_rate_cum"].transform("mean")
    df["n_missing_all_subjects"] = stu["n_missing"].transform("sum")
    df["subject_difficulty"] = df["subject_id"].map(difficulty).astype(float)
    df["week"] = df["week"].astype(int)
    return df[ID_COLS + [c for c in FEATURES if c != "week"]]


def compute(conn, terms: list[str]) -> pd.DataFrame:
    """Feature rows for the given terms (no writes)."""
    base = query_df(conn, WEEKLY_SQL, {"terms": terms})
    if base.empty:
        return pd.DataFrame(columns=ID_COLS + [c for c in FEATURES if c != "week"])
    parts = [_term_features(conn, term, b.reset_index(drop=True)) for term, b in base.groupby("term", sort=False)]
    difficulty = query_df(conn, "SELECT subject_id, difficulty::float8 AS d FROM core.subjects").set_index(
        "subject_id")["d"]
    return _cohort_context(pd.concat(parts, ignore_index=True), difficulty)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


# Per-section lookups (API timelines and section medians)
SECTION_INDEX = "CREATE INDEX IF NOT EXISTS weekly_snapshot_section ON features.weekly_snapshot (section_id, week)"


def _ensure_snapshot_table(conn) -> None:
    cols = [r[0] for r in conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = 'features'"
        " AND table_name = 'weekly_snapshot' ORDER BY ordinal_position")]
    expected = ID_COLS + [c for c in FEATURES if c != "week"]
    if cols == expected:
        conn.execute(SECTION_INDEX)
        return
    conn.execute("DROP TABLE IF EXISTS features.weekly_snapshot")  # feature set changed: rebuild
    feats = sql.SQL(", ").join(sql.SQL("{} real").format(sql.Identifier(c)) for c in expected[len(ID_COLS):])
    conn.execute(sql.SQL(
        "CREATE TABLE features.weekly_snapshot (student_key text NOT NULL, section_id text NOT NULL,"
        " subject_id text NOT NULL, term text NOT NULL, week smallint NOT NULL, {},"
        " PRIMARY KEY (student_key, section_id, week),"
        " FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments)").format(feats))
    conn.execute("CREATE INDEX ON features.weekly_snapshot (term, week)")
    conn.execute(SECTION_INDEX)


def write(conn, df: pd.DataFrame, terms: list[str]) -> None:
    from etl.load_synthetic import copy_frame

    _ensure_snapshot_table(conn)
    conn.execute("DELETE FROM features.weekly_snapshot WHERE term = ANY(%s)", [terms])
    copy_frame(conn, "features.weekly_snapshot", df)
    conn.execute("DELETE FROM features.labels WHERE term = ANY(%s)", [terms])
    conn.execute("""
        INSERT INTO features.labels (student_key, section_id, term, result, final_mark, at_risk)
        SELECT o.student_key, o.section_id, s.term, o.result, o.final_mark, o.result IN ('Fail', 'Withdrawn')
        FROM core.outcomes o JOIN core.sections s USING (section_id)
        WHERE s.term = ANY(%s)""", [terms])


def build(conn, terms: list[str] | None = None) -> pd.DataFrame:
    terms = terms or [t for (t,) in conn.execute("SELECT term FROM core.terms ORDER BY start_date")]
    df = compute(conn, terms)
    write(conn, df, terms)
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--terms", nargs="*", help="term ids (default: all)")
    a = ap.parse_args(argv)
    t = time.time()
    with psycopg.connect(settings.conninfo()) as conn:
        df = build(conn, a.terms)
        conn.commit()
    print(f"features.weekly_snapshot: {len(df):,} rows, {len(FEATURES)} features, "
          f"terms {sorted(df['term'].unique())} in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
