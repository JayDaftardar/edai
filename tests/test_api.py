"""Phase 6: API endpoints, auth scoping and access logging, against a seeded test database."""

import json

import joblib
import pandas as pd
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from api.auth import issue
from api.main import create_app
from etl.generate_synthetic import Params, write_run
from etl.load_synthetic import load_batch
from features.build_features import build
from ml import predict as predict_mod
from ml import train_classifier as tc
from ml.data import load_dataset, split_by_student
from ml.train_regressor import train_regressor

pytestmark = pytest.mark.db
TERM, VERSION = "2032-T1", "api-test"


@pytest.fixture(scope="module")
def seeded(test_db, tmp_path_factory):
    """One term loaded, features built, a quick model trained, predictions + explanations written, tokens issued."""
    tmp = tmp_path_factory.mktemp("api")
    run, _ = write_run(Params(students=300, seed=8, term=TERM, start_date=pd.Timestamp("2032-09-06").date()), tmp)
    assert load_batch(run, conninfo=test_db, report_dir=None)["status"] == "succeeded"
    with psycopg.connect(test_db) as conn, pytest.MonkeyPatch.context() as mp:
        build(conn)
        conn.commit()
        train, cal = split_by_student(load_dataset(conn, [TERM]))
        mp.setattr(tc, "GRID", {"max_depth": [3], "learning_rate": [0.1], "min_child_weight": [1]})
        model, params, _ = tc.train_xgb(train, cal, log=lambda *_: None)
        (tmp / VERSION).mkdir()
        joblib.dump(tc.calibrate(model, params, cal), tmp / VERSION / "classifier.joblib")
        joblib.dump(train_regressor(train, cal), tmp / VERSION / "regressor.joblib")
        mp.setattr(predict_mod, "ARTIFACTS", tmp)
        predict_mod.predict(conn, VERSION, [TERM], list(range(1, 17)))
        tokens = {"teacher": issue(conn, "T001"), "teacher2": issue(conn, "T002"),
                  "advisor": issue(conn, "A001"), "admin": issue(conn, "ADM01")}
        revoked = issue(conn, "T003")
        conn.execute("UPDATE core.api_tokens SET revoked_at = now() WHERE teacher_id = 'T003'")
        conn.commit()
    with TestClient(create_app(test_db)) as client:
        yield client, tokens, revoked, test_db


def H(tokens, who):
    return {"Authorization": f"Bearer {tokens[who]}"}


def db(conninfo, query, params=None):
    with psycopg.connect(conninfo, row_factory=dict_row) as conn:
        return conn.execute(query, params).fetchall()


def own_section(conninfo, teacher="T001"):
    return db(conninfo, "SELECT section_id, subject_id FROM core.sections WHERE teacher_id = %s ORDER BY 1",
              [teacher])[0]


# --- auth ------------------------------------------------------------------------------


def test_health_needs_no_token(seeded):
    client, *_ = seeded
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "database": True, "model_version": VERSION}


def test_missing_invalid_and_revoked_tokens_are_rejected(seeded):
    client, _, revoked, _ = seeded
    assert client.get("/sections").status_code == 401
    assert client.get("/sections", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/sections", headers={"Authorization": f"Bearer {revoked}"}).status_code == 401


def test_me_reports_role(seeded):
    client, tokens, *_ = seeded
    assert client.get("/me", headers=H(tokens, "advisor")).json()["role"] == "advisor"


def test_teacher_sees_only_own_sections_advisor_sees_all(seeded):
    client, tokens, _, conninfo = seeded
    mine = client.get("/sections", headers=H(tokens, "teacher")).json()
    assert mine and {s["teacher_id"] for s in mine} == {"T001"}
    everything = client.get("/sections", headers=H(tokens, "advisor")).json()
    assert len(everything) == len(db(conninfo, "SELECT 1 FROM core.sections WHERE term = %s", [TERM]))


def test_teacher_cannot_read_another_teachers_section(seeded):
    client, tokens, _, conninfo = seeded
    other = own_section(conninfo, "T002")["section_id"]
    assert client.get(f"/sections/{other}/students", headers=H(tokens, "teacher")).status_code == 403
    assert client.get(f"/sections/{other}/students", headers=H(tokens, "teacher2")).status_code == 200
    assert client.get(f"/sections/{other}/students", headers=H(tokens, "advisor")).status_code == 200
    assert client.get("/sections/NOPE/students", headers=H(tokens, "advisor")).status_code == 404


def test_teacher_cannot_read_students_outside_their_sections(seeded):
    client, tokens, _, conninfo = seeded
    other = own_section(conninfo, "T002")["section_id"]
    outsider = db(conninfo, """
        SELECT e.student_key FROM core.enrolments e WHERE e.section_id = %s AND NOT EXISTS (
            SELECT 1 FROM core.enrolments e2 JOIN core.sections s USING (section_id)
            WHERE e2.student_key = e.student_key AND s.teacher_id = 'T001') LIMIT 1""", [other])[0]["student_key"]
    for path in ["timeline", "explain"]:
        assert client.get(f"/students/{outsider}/{path}", headers=H(tokens, "teacher")).status_code == 404
        assert client.get(f"/students/{outsider}/{path}", headers=H(tokens, "advisor")).status_code == 200


def test_model_health_is_admin_only(seeded):
    client, tokens, *_ = seeded
    assert client.get("/model/health", headers=H(tokens, "teacher")).status_code == 403
    r = client.get("/model/health", headers=H(tokens, "admin")).json()
    assert r["model_version"] == VERSION and sum(r["predictions_by_term"][TERM].values()) > 0 and r["explanations"] > 0


# --- data correctness against the database --------------------------------------------------


def test_priority_list_matches_predictions(seeded):
    client, tokens, _, conninfo = seeded
    sec = own_section(conninfo)["section_id"]
    body = client.get(f"/sections/{sec}/students", params={"week": 6}, headers=H(tokens, "teacher")).json()
    expected = db(conninfo, """
        SELECT p.student_key, p.prob, p.band, prev.band AS prev_band FROM ml.predictions p
        JOIN ml.predictions prev ON prev.student_key = p.student_key AND prev.section_id = p.section_id
             AND prev.week = 5 AND prev.model_version = p.model_version
        WHERE p.section_id = %s AND p.week = 6 AND p.model_version = %s""", [sec, VERSION])
    rows = body["students"]
    assert body["week"] == 6 and body["model_version"] == VERSION and len(rows) == len(expected) > 0
    assert [r["probability"] for r in rows] == sorted((r["probability"] for r in rows), reverse=True)
    by_key = {e["student_key"]: e for e in expected}
    for r in rows:
        e = by_key[r["student_key"]]
        assert r["probability"] == pytest.approx(e["prob"]) and r["support_priority"] == e["band"]
        assert r["previous_priority"] == e["prev_band"] and len(r["top_reasons"]) <= 2


def test_explain_matches_stored_reasons(seeded):
    client, tokens, _, conninfo = seeded
    sec = own_section(conninfo)
    key = client.get(f"/sections/{sec['section_id']}/students", params={"week": 8},
                     headers=H(tokens, "teacher")).json()["students"][0]["student_key"]
    body = client.get(f"/students/{key}/explain", params={"week": 8, "subject": sec["subject_id"]},
                      headers=H(tokens, "teacher")).json()
    (s,) = body["sections"]
    stored = db(conninfo, """
        SELECT e.direction, e.reason FROM ml.explanations e JOIN ml.predictions p USING (prediction_id)
        WHERE p.student_key = %s AND p.section_id = %s AND p.week = 8 AND p.model_version = %s
        ORDER BY e.direction DESC, e.rank""", [key, sec["section_id"], VERSION])
    assert [r["reason"] for r in s["why_flagged"]] == [r["reason"] for r in stored if r["direction"] == "risk"]
    assert [r["reason"] for r in s["going_well"]] == [r["reason"] for r in stored if r["direction"] == "protective"]
    assert all(r["contribution"] > 0 for r in s["why_flagged"]) and all(r["contribution"] < 0 for r in s["going_well"])


def test_timeline_matches_features_and_is_scoped(seeded):
    client, tokens, _, conninfo = seeded
    sec = own_section(conninfo)["section_id"]
    key = db(conninfo, """SELECT e.student_key FROM core.enrolments e WHERE e.section_id = %s
                          AND (SELECT count(*) FROM core.enrolments x WHERE x.student_key = e.student_key) > 1
                          LIMIT 1""", [sec])[0]["student_key"]
    body = client.get(f"/students/{key}/timeline", headers=H(tokens, "teacher")).json()
    assert {s["section_id"] for s in body["sections"]} == {sec}       # other subjects are not this teacher's
    weeks = body["sections"][0]["weeks"]
    feats = db(conninfo, "SELECT week, att_rate_cum, n_late FROM features.weekly_snapshot WHERE student_key = %s"
                         " AND section_id = %s ORDER BY week", [key, sec])
    assert [w["week"] for w in weeks] == list(range(1, 17))
    for w, f in zip(weeks, feats, strict=True):
        assert w["attendance_term"] == pytest.approx(f["att_rate_cum"], nan_ok=True)
        assert w["late_submissions"] == int(f["n_late"]) and w["support_priority"] in {"High", "Medium", "Low"}
    advisor = client.get(f"/students/{key}/timeline", headers=H(tokens, "advisor")).json()
    assert len(advisor["sections"]) > 1


def test_subject_trends_scoping_and_hard_week(seeded):
    client, tokens, _, conninfo = seeded
    subj = own_section(conninfo)["subject_id"]
    body = client.get(f"/subjects/{subj}/trends", headers=H(tokens, "teacher")).json()
    n = db(conninfo, "SELECT count(*) AS n FROM core.enrolments JOIN core.sections s USING (section_id)"
                     " WHERE s.subject_id = %s", [subj])[0]["n"]
    assert [w["week"] for w in body["weeks"]] == list(range(1, 17)) and body["weeks"][0]["n_students"] == n
    hard = db(conninfo, "SELECT DISTINCT hard_week FROM ml.synthetic_truth WHERE subject_id = %s", [subj])[0]
    assert [w["week"] for w in body["weeks"] if w["hard_week_alert"]] == [hard["hard_week"]]
    other_subj = own_section(conninfo, "T002")["subject_id"]
    if other_subj != subj:
        teaches = db(conninfo, "SELECT 1 FROM core.sections WHERE teacher_id = 'T001' AND subject_id = %s",
                     [other_subj])
        if not teaches:
            assert client.get(f"/subjects/{other_subj}/trends", headers=H(tokens, "teacher")).status_code == 403
    assert client.get("/subjects/NOPE/trends", headers=H(tokens, "admin")).status_code == 404


# --- audit and wording -----------------------------------------------------------------------


def test_student_level_reads_are_logged(seeded):
    client, tokens, _, conninfo = seeded
    own = own_section(conninfo)
    sec = own["section_id"]
    before = db(conninfo, "SELECT count(*) AS n FROM audit.access_log")[0]["n"]
    body = client.get(f"/sections/{sec}/students", headers=H(tokens, "teacher")).json()
    key = body["students"][0]["student_key"]
    # one subject -> one section -> one log row (a read spanning several sections logs one row per section)
    client.get(f"/students/{key}/explain", params={"subject": own["subject_id"]}, headers=H(tokens, "teacher"))
    rows = db(conninfo, "SELECT user_id, role, path, section_id, student_key, n_students FROM audit.access_log"
                        " ORDER BY log_id DESC LIMIT 2")
    assert db(conninfo, "SELECT count(*) AS n FROM audit.access_log")[0]["n"] == before + 2
    assert rows[1] == {"user_id": "T001", "role": "teacher", "path": f"/sections/{sec}/students",
                       "section_id": sec, "student_key": None, "n_students": len(body["students"])}
    assert rows[0]["student_key"] == key and rows[0]["path"].endswith("/explain")


def test_api_never_exposes_demographics_or_labels(seeded):
    client, *_ = seeded
    spec = json.dumps(client.get("/openapi.json").json()).lower()
    for word in ["gender", "disability", "deprivation", "commuter", "age_band", "at-risk", "at_risk"]:
        assert word not in spec, word
