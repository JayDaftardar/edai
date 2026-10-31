"""Phase 2: validation rules (no DB) and the CSV -> raw -> core load (needs Postgres)."""

import json
import shutil

import pandas as pd
import psycopg
import pytest

from etl.generate_synthetic import Params, write_run
from etl.load_synthetic import DEFAULT_MAPPING, load_batch, pseudonymise, read_batch
from etl.validate import Mapping, Validator, terms_from_mapping, validate


@pytest.fixture(scope="module")
def clean_run(tmp_path_factory):
    run, _ = write_run(Params(students=60, seed=3, mess=False), tmp_path_factory.mktemp("clean"))
    return run


@pytest.fixture
def dirty(clean_run, tmp_path):
    """A copy of the clean run that a test can corrupt; returns (dir, read/edit helpers)."""
    d = tmp_path / clean_run.name
    shutil.copytree(clean_run, d)
    return d


def read(d, name):
    return pd.read_csv(d / f"{name}.csv", dtype=str, keep_default_na=False)


def write(d, name, df):
    df.to_csv(d / f"{name}.csv", index=False)


def run_validation(d):
    m = Mapping.load(DEFAULT_MAPPING)
    v = Validator(m, terms_from_mapping(m, d))
    frames, _ = read_batch(d, m, v)
    clean = validate(frames, v) if not v.blocking else {}
    return v, clean


def rules(v, table=None):
    return {i.rule for i in v.issues if table is None or i.table_name == table}


# --- validation rules on dirty fixtures --------------------------------------


def test_clean_batch_has_no_errors(clean_run):
    v, clean = run_validation(clean_run)
    assert not [i for i in v.issues if i.severity in ("blocking", "error")]
    assert len(clean["attendance"]) == len(read(clean_run, "attendance"))


def test_score_out_of_range_is_nulled_not_dropped(dirty):
    a = read(dirty, "assessments")
    a.loc[0, "score"], a.loc[1, "score"] = "250", "-3"
    write(dirty, "assessments", a)
    v, clean = run_validation(dirty)
    assert v.stats["assessments"]["nulled"] == 2
    assert len(clean["assessments"]) == len(a)  # rows kept, score set NULL
    assert [i.row_ref for i in v.issues if i.rule == "score_out_of_range"] == ["line 2", "line 3"]


def test_dates_outside_term_and_unparseable_are_rejected(dirty):
    att = read(dirty, "attendance")
    att.loc[0, "class_date"] = "2031-01-01"
    att.loc[1, "class_date"] = "31/31/2026"
    att.loc[2, "class_date"] = "15/09/2026"     # valid alternative format -> normalised
    write(dirty, "attendance", att)
    v, clean = run_validation(dirty)
    assert {"date_outside_term", "unparseable_date", "date_format_normalised"} <= rules(v, "attendance")
    assert v.stats["attendance"]["rejected"] == 2
    assert len(clean["attendance"]) == len(att) - 2


def test_duplicates_exact_and_conflicting(dirty):
    att = read(dirty, "attendance")
    conflict = att.iloc[[1]].assign(present=lambda d: d["present"].map({"1": "0", "0": "1"}))
    write(dirty, "attendance", pd.concat([att, att.iloc[[0]], conflict], ignore_index=True))
    v, clean = run_validation(dirty)
    assert {"duplicate_row", "conflicting_duplicate"} <= rules(v, "attendance")
    assert not clean["attendance"].duplicated(["student_id", "section_id", "class_date"]).any()
    key = att.iloc[1][["student_id", "section_id"]].tolist()
    row = clean["attendance"][(clean["attendance"]["student_id"] == key[0])
                              & (clean["attendance"]["section_id"] == key[1])
                              & (clean["attendance"]["class_date"] == pd.Timestamp(att.iloc[1]["class_date"]))]
    assert len(row) == 1 and pd.isna(row["present"].iloc[0])  # disagreement -> unknown, not a guess


def test_orphan_enrolment_and_unenrolled_records(dirty):
    e = read(dirty, "enrolments")
    write(dirty, "enrolments", pd.concat([e, pd.DataFrame([{"student_id": "GHOST", "section_id":
                                                             e.loc[0, "section_id"]}])]))
    act = read(dirty, "activity")
    act.loc[0, "student_id"] = "GHOST"
    write(dirty, "activity", act)
    v, _ = run_validation(dirty)
    assert "orphan_row" in rules(v, "enrolments")
    assert "not_enrolled" in rules(v, "activity")


def test_blank_attendance_is_null_not_absent(dirty):
    att = read(dirty, "attendance")
    att.loc[:4, "present"] = ""
    write(dirty, "attendance", att)
    v, clean = run_validation(dirty)
    assert sum(i.rule == "value_not_recorded" for i in v.issues) == 5
    assert clean["attendance"]["present"].isna().sum() == 5


def test_whole_assessment_missing_is_reported_once(dirty):
    a = read(dirty, "assessments")
    sec = a.loc[0, "section_id"]
    a.loc[(a["section_id"] == sec) & (a["assessment_id"] == "Q03"), "score"] = ""
    write(dirty, "assessments", a)
    v, _ = run_validation(dirty)
    hits = [i for i in v.issues if i.rule == "marks_missing_for_assessment"]
    assert len(hits) == 1 and hits[0].row_ref == f"section {sec} / Q03"


def test_status_inconsistent_with_timestamp(dirty):
    s = read(dirty, "submissions")
    i = s.index[s["status"] == "on_time"][0]
    s.loc[i, "status"] = "late"
    write(dirty, "submissions", s)
    v, _ = run_validation(dirty)
    assert "status_inconsistent" in rules(v, "submissions")


def test_section_week_with_no_records_is_flagged(dirty):
    att = read(dirty, "attendance")
    sec = att.loc[0, "section_id"]
    week = (pd.to_datetime(att["class_date"]) - pd.Timestamp("2026-09-07")).dt.days // 7 + 1
    write(dirty, "attendance", att[~((att["section_id"] == sec) & (week == 5))])
    v, _ = run_validation(dirty)
    gaps = [i.row_ref for i in v.issues if i.rule == "section_week_no_records"]
    assert gaps == [f"section {sec} / week 5"]


def test_invalid_categories_and_numbers(dirty):
    a = read(dirty, "assessments")
    a.loc[0, "type"], a.loc[1, "score"], a.loc[2, "week"] = "exam", "abc", "2.5"
    write(dirty, "assessments", a)
    v, _ = run_validation(dirty)
    assert {"invalid_category", "not_a_number"} <= rules(v, "assessments")
    assert v.stats["assessments"]["rejected"] == 3


@pytest.mark.parametrize("damage,rule", [
    (lambda d: (d / "attendance.csv").unlink(), "missing_file"),
    (lambda d: write(d, "activity", read(d, "activity").drop(columns="clicks")), "missing_column"),
    (lambda d: write(d, "activity", read(d, "activity").assign(activity_date="not a date")),
     "reject_rate_exceeded"),
])
def test_blocking_problems(dirty, damage, rule):
    damage(dirty)
    v, _ = run_validation(dirty)
    assert rule in {i.rule for i in v.blocking}


def test_optional_tables_may_be_absent(dirty):
    (dirty / "demographics.csv").unlink()
    (dirty / "outcomes.csv").unlink()
    v, clean = run_validation(dirty)
    assert not v.blocking and "outcomes" not in clean


def test_pseudonymise_is_stable_and_salted():
    ids = pd.Series(["S1", "S2", "S1"])
    a, b = pseudonymise(ids, "salt-a"), pseudonymise(ids, "salt-b")
    assert a[0] == a[2] and a[0] != a[1] and a[0] != b[0] and len(a[0]) == 24
    with pytest.raises(RuntimeError):
        pseudonymise(ids, "")


# --- end-to-end load into a test database ----------------------------------------


@pytest.fixture(scope="module")
def messy_run(tmp_path_factory):
    run, _ = write_run(Params(students=150, seed=21), tmp_path_factory.mktemp("messy"))
    return run


@pytest.mark.db
def test_load_detects_injected_mess_and_reconciles(test_db, messy_run, tmp_path):
    r = load_batch(messy_run, conninfo=test_db, report_dir=tmp_path)
    assert r["status"] == "succeeded"
    mess = json.loads((messy_run / "manifest.json").read_text())["mess"]
    by_rule = {(i["table"], i["rule"]): i["rows"] for i in r["issue_summary"]["by_rule"]}

    assert by_rule[("assessments", "score_out_of_range")] == mess["out_of_range_scores"]
    assert by_rule[("assessments", "marks_missing_for_assessment")] == mess["missing_quiz_marks"]["rows"]
    assert by_rule[("attendance", "duplicate_row")] == mess["attendance_duplicates"]
    assert by_rule[("attendance", "conflicting_duplicate")] == mess["attendance_conflicting_duplicates"]
    assert by_rule[("submissions", "duplicate_row")] == mess["submission_duplicates"]
    assert by_rule[("submissions", "timestamp_format_normalised")] == mess["submission_ddmmyyyy_timestamps"]
    # duplicates can copy a blank/odd-format row, so these may be slightly higher than injected
    dups = mess["attendance_duplicates"] + mess["attendance_conflicting_duplicates"]
    assert 0 <= by_rule[("attendance", "value_not_recorded")] - mess["attendance_missing_present"] <= dups
    assert 0 <= by_rule[("attendance", "date_format_normalised")] - mess["attendance_ddmmyyyy_dates"] <= dups

    for t, c in r["row_counts"].items():
        assert c["raw"] == c["csv"], t
        assert c["clean"] == c["csv"] - c["duplicates"] - c["rejected"], t
        assert c["in_core"] == c["clean"], t

    with psycopg.connect(test_db) as conn:
        n_issues = conn.execute("SELECT sum(n_rows) FROM audit.etl_issues WHERE run_id = %s",
                                [r["run_id"]]).fetchone()[0]
        assert n_issues == sum(by_rule.values())
        assert conn.execute("SELECT status FROM audit.etl_runs WHERE run_id = %s",
                            [r["run_id"]]).fetchone()[0] == "succeeded"


@pytest.mark.db
def test_reload_is_idempotent(test_db, messy_run, tmp_path):
    load_batch(messy_run, conninfo=test_db, report_dir=None)
    with psycopg.connect(test_db) as conn:
        before = {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                  for t in ["core.attendance", "core.activity", "raw.attendance", "restricted.student_id_map"]}
    r = load_batch(messy_run, conninfo=test_db, report_dir=None)
    assert all(c["inserted"] == 0 and c["updated"] == 0 for c in r["row_counts"].values())
    with psycopg.connect(test_db) as conn:
        after = {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in before}
    assert before == after


@pytest.mark.db
def test_core_holds_no_source_student_ids(test_db, messy_run):
    load_batch(messy_run, conninfo=test_db, report_dir=None)
    src = set(pd.read_csv(messy_run / "students.csv")["student_id"])
    with psycopg.connect(test_db) as conn:
        keys = {k for (k,) in conn.execute("SELECT student_key FROM core.students")}
        mapped = conn.execute("SELECT count(*) FROM restricted.student_id_map WHERE source_id = ANY(%s)",
                              [list(src)]).fetchone()[0]
        truth = conn.execute("SELECT count(*) FROM ml.synthetic_truth").fetchone()[0]
    assert not keys & src
    assert mapped == len(src)
    assert truth > 0


@pytest.mark.db
def test_blocking_run_leaves_core_untouched(test_db, messy_run, tmp_path):
    bad = tmp_path / "bad"
    shutil.copytree(messy_run, bad)
    (bad / "manifest.json").write_text((messy_run / "manifest.json").read_text()
                                       .replace(messy_run.name, "broken-batch"))
    write(bad, "activity", read(bad, "activity").drop(columns="clicks"))
    with psycopg.connect(test_db) as conn:
        before = conn.execute("SELECT count(*) FROM core.activity").fetchone()[0]
    r = load_batch(bad, conninfo=test_db, report_dir=None)
    assert r["status"] == "failed" and any(b["rule"] == "missing_column" for b in r["blocking"])
    with psycopg.connect(test_db) as conn:
        assert conn.execute("SELECT count(*) FROM core.activity").fetchone()[0] == before
        assert conn.execute("SELECT status FROM audit.etl_runs WHERE run_id = %s",
                            [r["run_id"]]).fetchone()[0] == "failed"
