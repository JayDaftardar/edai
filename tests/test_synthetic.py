"""Phase 1: synthetic data generator."""

import filecmp

import numpy as np
import pandas as pd
import pytest

from etl.generate_synthetic import (
    ARCHETYPES,
    DEFAULT_MIX,
    WEEKS,
    Params,
    generate,
    parse_mix,
    write_run,
)
from etl.realism import TARGETS, brief_example, compute_metrics, enrolment_summary


@pytest.fixture(scope="module")
def tables():
    return generate(Params(seed=42))


@pytest.fixture(scope="module")
def metrics(tables):
    return compute_metrics(tables)


def in_band(name, value):
    lo, hi = TARGETS[name]
    return (lo is None or value >= lo) and (hi is None or value <= hi)


# --- reproducibility --------------------------------------------------------


def test_same_seed_identical_output(tmp_path):
    p = Params(students=200, seed=11)
    a, _ = write_run(p, tmp_path / "a")
    b, _ = write_run(p, tmp_path / "b")
    files = sorted(f.name for f in a.iterdir())
    match, mismatch, errors = filecmp.cmpfiles(a, b, files, shallow=False)
    assert not mismatch and not errors and len(match) == len(files) > 10


def test_different_seed_differs():
    a = generate(Params(students=200, seed=1))["outcomes"]
    b = generate(Params(students=200, seed=2))["outcomes"]
    assert not a.equals(b)


# --- realism targets ---------------------------------------------------------


def test_archetype_shares_match_mix(metrics):
    for a in ARCHETYPES:
        assert metrics["archetype_share"][a] == pytest.approx(DEFAULT_MIX[a], abs=0.01)


def test_custom_mix_is_respected():
    mix = parse_mix("shock=0.20")
    t = generate(Params(students=500, seed=3, archetype_mix=mix))
    share = t["synthetic_truth"].drop_duplicates("student_id")["archetype"].value_counts(normalize=True)
    assert share["shock"] == pytest.approx(0.20 / sum(mix.values()), abs=0.01)


@pytest.mark.parametrize("name", list(TARGETS))
def test_realism_target(metrics, name):
    assert in_band(name, metrics[name]), f"{name}={metrics[name]:.3f} outside {TARGETS[name]}"


def test_brief_example_is_mostly_time_management(tables):
    ex = brief_example(enrolment_summary(tables))
    assert ex["archetype"].value_counts(normalize=True)["time"] > 0.5


def test_risk_ordering_by_archetype(metrics):
    r = metrics["risk_rate_by_archetype"]
    assert r["high"] < r["steady"] < min(r["content"], r["time"], r["disengage"], r["shock"])


def test_hard_week_dips_cohort_scores(tables):
    q = tables["assessments"].query("type == 'quiz'")
    sec = tables["sections"].set_index("section_id")["subject_id"]
    q = q.assign(subject_id=q["section_id"].map(sec), pct=q["score"] / q["max_score"])
    hard = tables["synthetic_truth"].drop_duplicates("subject_id").set_index("subject_id")["hard_week"]
    weekly = q.groupby(["subject_id", "week"])["pct"].median().unstack()
    for subj, week in hard.items():
        others = weekly.loc[subj].drop(week)
        assert weekly.loc[subj, week] < others.min(), subj


# --- data integrity of the clean tables --------------------------------------


def test_clean_tables_are_valid(tables):
    p = Params()
    start, end = pd.Timestamp(p.start_date), pd.Timestamp(p.start_date) + pd.Timedelta(weeks=WEEKS)
    a = tables["assessments"]
    assert a["score"].between(0, a["max_score"]).all()
    assert tables["attendance"]["class_date"].between(start, end).all()
    assert tables["activity"]["activity_date"].between(start, end).all()
    assert not tables["attendance"].duplicated(["student_id", "section_id", "class_date"]).any()

    sub = tables["submissions"].merge(tables["assignments"], on="assignment_id")
    submitted = sub[sub["status"] != "missing"]
    assert ((submitted["submitted_at"] > submitted["due_at"]) == (submitted["status"] == "late")).all()
    assert sub.loc[sub["status"] == "missing", "submitted_at"].isna().all()

    enrol = set(map(tuple, tables["enrolments"].to_numpy()))
    for name in ["attendance", "assessments", "activity", "outcomes"]:
        keys = tables[name][["student_id", "section_id"]].drop_duplicates().to_numpy()
        assert set(map(tuple, keys)) <= enrol, name


def test_withdrawn_students_have_no_records_after_withdrawal(tables):
    truth = tables["synthetic_truth"].dropna(subset=["withdraw_week"])
    assert len(truth) > 0
    start = pd.Timestamp(Params().start_date)
    att = tables["attendance"].merge(truth[["student_id", "section_id", "withdraw_week"]])
    week = (att["class_date"] - start).dt.days // 7 + 1
    assert (week <= att["withdraw_week"]).all()
    out = tables["outcomes"].merge(truth[["student_id", "section_id"]])
    assert (out["result"] == "Withdrawn").all() and out["final_mark"].isna().all()


def test_truth_causes_are_consistent(tables):
    t = tables["synthetic_truth"]
    assert set(t["primary_cause"]) <= {"none", "content", "time_management", "disengagement", "shock"}
    content = t[t["archetype"] == "content"]
    assert (content["struggle_subject"] == (content["primary_cause"] == "content")).all()
    assert t.loc[t["primary_cause"] == "none", "onset_week"].isna().all()
    assert t.loc[t["primary_cause"] != "none", "onset_week"].notna().all()


# --- bias flag ----------------------------------------------------------------


def test_bias_flag_only_changes_commuter_attendance(metrics):
    biased = generate(Params(seed=42, bias=True))
    m = compute_metrics(biased)
    assert abs(metrics["commuter_attendance_gap"]) < 0.01
    assert m["commuter_attendance_gap"] < -0.03
    # ability is untouched: outcomes identical with and without bias
    clean = generate(Params(seed=42))
    pd.testing.assert_frame_equal(clean["outcomes"], biased["outcomes"])


# --- mess injection -------------------------------------------------------------


def test_mess_is_injected_and_logged(tmp_path):
    import json

    run, clean = write_run(Params(students=300, seed=5), tmp_path)
    log = json.loads((run / "manifest.json").read_text())["mess"]

    att = pd.read_csv(run / "attendance.csv", dtype=str)
    original = att.iloc[: len(clean["attendance"])]  # duplicates are appended after the original rows
    assert original["present"].isna().sum() == log["attendance_missing_present"]
    assert original["class_date"].str.contains("/").sum() == log["attendance_ddmmyyyy_dates"]
    assert len(att) == len(clean["attendance"]) + log["attendance_duplicates"] + log[
        "attendance_conflicting_duplicates"]

    a = pd.read_csv(run / "assessments.csv")
    miss = log["missing_quiz_marks"]
    lost = a[(a["section_id"] == miss["section_id"]) & (a["assessment_id"] == miss["assessment_id"])]
    assert len(lost) == miss["rows"] > 0 and lost["score"].isna().all()
    assert (a["score"] > a["max_score"]).sum() == log["out_of_range_scores"]

    sub = pd.read_csv(run / "submissions.csv", dtype=str)
    assert sub.duplicated().sum() >= log["submission_duplicates"]
    # the answer key is never messed with
    truth = pd.read_csv(run / "synthetic_truth.csv")
    assert len(truth) == len(clean["synthetic_truth"])


def test_mess_off_writes_clean_files(tmp_path):
    run, clean = write_run(Params(students=200, seed=5, mess=False), tmp_path)
    att = pd.read_csv(run / "attendance.csv", dtype=str)
    assert len(att) == len(clean["attendance"])
    assert att["present"].notna().all() and not att["class_date"].str.contains("/").any()


def test_demographics_not_in_truth_or_indicators(tables):
    protected = {"gender", "age_band", "disability", "deprivation_band", "commuter"}
    for name, df in tables.items():
        if name != "demographics":
            assert not protected & set(df.columns), name


def test_noise_knob_makes_prediction_harder():
    easy = compute_metrics(generate(Params(students=800, seed=9, noise=0.5)))["naive_auc_week16"]
    hard = compute_metrics(generate(Params(students=800, seed=9, noise=2.0)))["naive_auc_week16"]
    assert hard < easy and np.isfinite(hard)
