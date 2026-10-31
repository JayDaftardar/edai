"""Phase 3: weekly feature pipeline, including leakage guards."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import psycopg
import pytest

from etl.generate_synthetic import Params, write_run
from etl.load_synthetic import load_batch
from features.build_features import FEATURES, build, compute, local_tz, query_df, rolling_slope

PROTECTED = {"gender", "age_band", "disability", "deprivation_band", "commuter"}
OUTCOME_LIKE = {"final_mark", "result", "at_risk", "archetype", "primary_cause", "status"}


# --- pure helpers ----------------------------------------------------------------


def test_rolling_slope_recovers_linear_trend():
    y = np.array([[1.0, 2, 3, 4, 5, 6], [5, np.nan, 3, np.nan, 1, 0]])
    s = rolling_slope(y, window=4)
    assert np.isnan(s[0, 0])                      # one point is not a trend
    np.testing.assert_allclose(s[0, 1:], 1.0)
    assert s[1, 4] == pytest.approx(-1.0)        # NaN weeks are skipped


def test_feature_list_has_no_protected_or_outcome_columns():
    assert not (PROTECTED | OUTCOME_LIKE) & set(FEATURES)
    assert len(FEATURES) == len(set(FEATURES))


# --- built on a loaded synthetic term ----------------------------------------------


@pytest.fixture(scope="module")
def loaded(test_db, tmp_path_factory):
    run, _ = write_run(Params(students=400, seed=21), tmp_path_factory.mktemp("feat"))
    assert load_batch(run, conninfo=test_db, report_dir=None)["status"] == "succeeded"
    with psycopg.connect(test_db) as conn:
        df = build(conn)
        conn.commit()
        truth = query_df(conn, "SELECT student_key, section_id, archetype FROM ml.synthetic_truth")
    return test_db, df.merge(truth, on=["student_key", "section_id"])


def test_one_row_per_enrolment_week(loaded):
    conninfo, df = loaded
    with psycopg.connect(conninfo) as conn:
        n_enrol = conn.execute("SELECT count(*) FROM core.enrolments").fetchone()[0]
        n_rows = conn.execute("SELECT count(*) FROM features.weekly_snapshot").fetchone()[0]
        n_labels = conn.execute("SELECT count(*) FROM features.labels").fetchone()[0]
    assert len(df) == n_rows == n_enrol * 16
    assert n_labels == n_enrol
    assert not df.duplicated(["student_key", "section_id", "week"]).any()


def truncate_after(conn, week: int) -> None:
    """Delete everything that happens after the end of `week` (and all outcomes)."""
    start = conn.execute("SELECT start_date FROM core.terms").fetchone()[0]
    cutoff_date = start + timedelta(days=7 * week)
    cutoff_ts = datetime.combine(cutoff_date, datetime.min.time(), tzinfo=local_tz())
    conn.execute("DELETE FROM core.attendance WHERE class_date >= %s", [cutoff_date])
    conn.execute("DELETE FROM core.activity WHERE activity_date >= %s", [cutoff_date])
    conn.execute("DELETE FROM core.assessments WHERE week > %s", [week])
    # submissions made after the cutoff did not exist yet; the final status is not knowable either
    conn.execute("UPDATE core.submissions SET submitted_at = NULL, grade = NULL, status = 'missing'"
                 " WHERE submitted_at >= %s", [cutoff_ts])
    conn.execute("UPDATE core.submissions SET status = 'missing' WHERE submitted_at IS NULL")
    conn.execute("DELETE FROM features.labels")
    conn.execute("DELETE FROM ml.synthetic_truth")
    conn.execute("DELETE FROM core.outcomes")


@pytest.mark.parametrize("week", [3, 6, 10])
def test_no_leakage_features_match_truncated_data(loaded, week):
    """Features for weeks <= k must be identical when computed from data truncated at week k."""
    conninfo, full = loaded
    with psycopg.connect(conninfo) as conn:
        term = conn.execute("SELECT term FROM core.terms").fetchone()[0]
        truncate_after(conn, week)
        trunc = compute(conn, [term])
        conn.rollback()
    key = ["student_key", "section_id", "week"]
    a = full[full["week"] <= week].sort_values(key).reset_index(drop=True)
    b = trunc[trunc["week"] <= week].sort_values(key).reset_index(drop=True)
    assert len(a) == len(b) > 0
    for f in FEATURES:
        np.testing.assert_allclose(a[f].astype(float), b[f].astype(float), rtol=1e-9, atol=1e-12,
                                   equal_nan=True, err_msg=f"feature {f} leaks future data at week {week}")


def test_unrecorded_attendance_is_missing_not_absent(loaded):
    conninfo, df = loaded
    with psycopg.connect(conninfo) as conn:
        row = conn.execute("""
            SELECT a.student_key, a.section_id, count(*) FILTER (WHERE present) AS att, count(present) AS rec,
                   count(*) AS n
            FROM core.attendance a GROUP BY 1, 2 HAVING count(*) > count(present) LIMIT 1""").fetchone()
    assert row, "fixture should contain blank attendance marks"
    sk, sec, att, rec, n = row
    last = df[(df["student_key"] == sk) & (df["section_id"] == sec) & (df["week"] == 16)].iloc[0]
    assert last["att_rate_cum"] == pytest.approx(att / rec)     # blanks excluded, not counted absent
    assert last["att_unrecorded_share"] > 0


def test_brief_example_signature(loaded):
    """Time-management students: stable attendance, falling scores vs own baseline, rising late count."""
    _, df = loaded
    w = df[df["week"] == 12].groupby("archetype")[["att_rate_4w", "score_vs_baseline", "n_late"]].mean()
    assert abs(w.loc["time", "att_rate_4w"] - w.loc["steady", "att_rate_4w"]) < 0.05
    assert w.loc["time", "score_vs_baseline"] < w.loc["steady", "score_vs_baseline"]
    assert w.loc["time", "n_late"] > 2 * w.loc["steady", "n_late"]
    early = df[(df["archetype"] == "time") & (df["week"] == 4)]["n_late"].mean()
    assert w.loc["time", "n_late"] > early


def test_disengagement_shows_in_activity_and_attendance(loaded):
    _, df = loaded
    w = df[df["week"] == 14].groupby("archetype")[["att_rate_4w", "clicks_drop", "inactivity_days"]].mean()
    assert w.loc["disengage", "att_rate_4w"] < w.loc["steady", "att_rate_4w"] - 0.1
    assert w.loc["disengage", "clicks_drop"] < w.loc["steady", "clicks_drop"]


def test_hard_week_visible_in_subject_context(loaded):
    conninfo, df = loaded
    with psycopg.connect(conninfo) as conn:
        hard = dict(conn.execute("SELECT DISTINCT subject_id, hard_week FROM ml.synthetic_truth").fetchall())
    med = df.groupby(["subject_id", "week"])["subject_week_median_pct"].first().unstack()
    for subj, wk in hard.items():
        assert med.loc[subj, wk] == pd.Series(med.loc[subj]).min(), subj
