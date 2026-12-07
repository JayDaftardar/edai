"""Phase 9: fairness monitor, proxy audit, mitigation, privileges, retention and responsible-use guards."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import pytest
from psycopg.rows import dict_row

from config import ROOT, settings
from etl.generate_synthetic import Params, write_run
from etl.load_synthetic import load_batch
from features.build_features import FEATURES, build
from ml import fairness as fa
from ml import mitigate, retention
from ml import predict as predict_mod
from tests.conftest import TEST_DB, VERSION

# --- the monitor on constructed data (no DB) ---------------------------------------------------------------


def make_frames(n=3000, seed=0, fpr_boost=0.0, small_group=False):
    """Students in group A/B (50/50, optionally a tiny group C), 4 subjects each, 3 weeks. With fpr_boost, group B
    students who don't need support are flagged more often."""
    rng = np.random.default_rng(seed)
    groups = rng.choice(["A", "B"], n)
    if small_group:
        groups[:40] = "C"
    demo = pd.DataFrame({"student_key": [f"s{i}" for i in range(n)], "g": groups})
    rows = []
    for i in range(n):
        for sec in range(4):
            risk = rng.random() < 0.25
            for week in fa.EVAL_WEEKS:
                p_flag = (0.8 if risk else 0.10) + (fpr_boost if (groups[i] == "B" and not risk) else 0)
                flag = rng.random() < p_flag
                rows.append((f"s{i}", f"sec{sec}", week, 0.7 if flag else 0.1, "High" if flag else "Low", risk))
    return pd.DataFrame(rows, columns=["student_key", "section_id", "week", "prob", "band", "at_risk"]), demo


@pytest.fixture(autouse=True)
def one_attribute(monkeypatch):
    monkeypatch.setattr(fa, "GROUP_ATTRS", {"g": "G"})


def audit(pred, demo):
    table = fa.outcome_audit(pred, demo, boot=100)
    return table, fa.outcome_alerts(table)


def test_group_metrics_match_hand_computation():
    pred, demo = make_frames(n=300, seed=1)
    d = pred.merge(demo, on="student_key")
    t, _ = audit(pred, demo)
    a = d[d["g"] == "A"]
    flag = a["band"] != "Low"
    row = t[t["group"] == "A"].iloc[0]
    assert row["flag_rate"] == pytest.approx(flag.mean())
    assert row["recall"] == pytest.approx(flag[a["at_risk"]].mean())
    assert row["fpr"] == pytest.approx(flag[~a["at_risk"]].mean())
    assert row["miss_rate"] == pytest.approx(1 - row["recall"])
    assert row["calibration_gap"] == pytest.approx(a["prob"].mean() - a["at_risk"].mean())


def test_no_alerts_without_disparity():
    pred, demo = make_frames(seed=2)
    assert audit(pred, demo)[1] == []


def test_planted_false_positive_gap_is_detected_with_an_interval():
    pred, demo = make_frames(seed=3, fpr_boost=0.12)
    table, alerts = audit(pred, demo)
    fpr = [a for a in alerts if a["metric"] == "fpr_gap"]
    assert fpr and abs(fpr[0]["gap"]) > 0.05
    b = table[table["group"] == "B"].iloc[0]
    assert b["fpr_gap_lo"] > 0 and 0.08 < b["fpr_gap_vs_rest"] < 0.17
    assert {a["metric"] for a in alerts} >= {"fpr_gap", "flag_rate_gap"}


def test_small_gap_inside_the_noise_does_not_alert():
    pred, demo = make_frames(n=1200, seed=4, fpr_boost=0.03)   # below tolerance and uncertain
    assert not [a for a in audit(pred, demo)[1] if a["metric"] == "fpr_gap"]


def test_tiny_groups_never_alert_but_are_reported():
    pred, demo = make_frames(seed=5, small_group=True)
    pred.loc[pred["student_key"].isin(demo.loc[demo["g"] == "C", "student_key"]), "band"] = "High"   # extreme gap
    table, alerts = audit(pred, demo)
    c = table[table["group"] == "C"].iloc[0]
    assert c["n_enrol"] < fa.MIN_SUPPORT and c["flag_rate"] == 1.0
    assert not [a for a in alerts if "C " in a["detail"]]


def test_calibration_is_judged_against_the_overall():
    pred, demo = make_frames(seed=6)
    pred["prob"] += 0.15                                      # everyone over-predicted: model drift, not unfairness
    assert not [a for a in audit(pred, demo)[1] if a["metric"] == "calibration_gap"]


def test_proxy_audit_finds_a_planted_proxy_and_stays_quiet_otherwise(monkeypatch):
    rng = np.random.default_rng(7)
    n = 1500
    demo = pd.DataFrame({"student_key": [f"s{i}" for i in range(n)], "g": rng.choice(["A", "B"], n)})
    feat = pd.DataFrame({"student_key": demo["student_key"], "section_id": "x", "week": 8})
    for f in FEATURES:
        feat[f] = rng.normal(size=n)
    proxy_free = fa.proxy_audit(feat, demo, FEATURES)
    assert fa.proxy_alerts(proxy_free) == []
    feat["att_rate_cum"] += np.where(demo["g"] == "B", -1.0, 0.0)   # group B differs by one standard deviation
    alerts = fa.proxy_alerts(fa.proxy_audit(feat, demo, FEATURES))
    assert {a["metric"] for a in alerts} == {"proxy_smd", "proxy_joint_auc"}
    assert "att_rate_cum" in alerts[0]["detail"] or "att_rate_cum" in alerts[1]["detail"]


# --- integration: bias off vs on, mitigation, storage, API (needs Postgres) ---------------------------------------

TWIN_OFF, TWIN_ON = "2033-T1", "2034-T1"


@pytest.fixture(scope="module")
def twins(seeded, tmp_path_factory, monkeypatch_module):
    """Two cohorts with the same seed, one with --bias on, scored by the seeded model."""
    client, tokens, _, conninfo = seeded
    out = tmp_path_factory.mktemp("twins")
    for term, start, bias in [(TWIN_OFF, "2033-09-05", False), (TWIN_ON, "2034-09-04", True)]:
        run, _ = write_run(Params(students=700, seed=17, term=term, bias=bias, mess=False,
                                  start_date=pd.Timestamp(start).date()), out)
        assert load_batch(run, conninfo=conninfo, report_dir=None)["status"] == "succeeded"
    monkeypatch_module.setattr(predict_mod, "ARTIFACTS", client.app.state.test_artifacts)
    with psycopg.connect(conninfo) as conn:
        build(conn, [TWIN_OFF, TWIN_ON])
        predict_mod.predict(conn, VERSION, [TWIN_OFF, TWIN_ON], list(range(1, 17)))
        conn.commit()
    return client, tokens, conninfo


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as mp:
        yield mp


@pytest.mark.db
def test_monitor_catches_the_bias_twin_and_not_the_clean_one(twins, monkeypatch):
    monkeypatch.setattr(fa, "GROUP_ATTRS", {"commuter": "Commuter", "gender": "Gender"})
    _, _, conninfo = twins
    with psycopg.connect(conninfo) as conn:
        clean = fa.monitor(conn, TWIN_OFF, VERSION, "monitor", boot=40)
        biased = fa.monitor(conn, TWIN_ON, VERSION, "bias-on", boot=40)
    assert clean.alerts.empty, clean.alerts.to_dict("records")
    hit = biased.alerts[biased.alerts["group_attr"] == "commuter"]
    assert {"proxy_smd", "proxy_joint_auc"} <= set(hit["metric"])
    assert any("att_rate" in d for d in hit[hit["metric"] == "proxy_smd"]["detail"])
    # outcome direction is right even when the gap is small: commuters get more false positives

    def commuter_fpr_gap(r):
        return r.groups.query("group_attr == 'commuter' and group == 'Yes'")["fpr_gap_vs_rest"].iloc[0]

    assert commuter_fpr_gap(biased) > commuter_fpr_gap(clean)


@pytest.mark.db
def test_mitigation_drops_attendance_proxies_and_silences_the_monitor(twins, monkeypatch):
    monkeypatch.setattr(fa, "GROUP_ATTRS", {"commuter": "Commuter"})
    _, _, conninfo = twins
    with psycopg.connect(conninfo) as conn:
        demo, feat = fa.fetch_demographics(conn), fa.feature_frame(conn, TWIN_ON)
    keep, trace = mitigate.choose_features(feat, demo, "commuter", log=lambda *_: None)
    dropped = set(FEATURES) - set(keep)
    assert {"att_rate_all_subjects", "att_rate_cum"} <= dropped
    assert all(f.startswith("att_") or f == "consec_absences" for f in dropped), dropped   # attendance family only
    assert fa.proxy_alerts(fa.proxy_audit(feat, demo, keep, attrs=["commuter"])) == []
    assert trace[-1]["dropped"].startswith("(none")


@pytest.mark.db
def test_run_storage_and_admin_api(twins, monkeypatch):
    monkeypatch.setattr(fa, "GROUP_ATTRS", {"commuter": "Commuter", "gender": "Gender"})
    client, tokens, conninfo = twins
    with psycopg.connect(conninfo) as conn:
        run = fa.monitor(conn, TWIN_ON, VERSION, "bias-on", boot=40)
        fa.write_run(conn, run)
        conn.commit()
        n = conn.execute("SELECT count(*) FROM ml.fairness_runs WHERE run_id = %s", [run.run_id]).fetchone()[0]
    assert n == len(run.groups) * len(fa.STORED_METRICS)
    h = {"Authorization": f"Bearer {tokens['admin']}"}
    body = client.get("/fairness/latest", params={"term": TWIN_ON}, headers=h).json()
    (got,) = body["runs"]
    assert got["scenario"] == "bias-on" and {a["metric"] for a in got["alerts"]} >= {"proxy_smd"}
    yes = next(g for g in got["groups"] if g["group_attr"] == "commuter" and g["group"] == "Yes")
    assert yes["metrics"]["flag_rate"] == pytest.approx(
        run.groups.query("group_attr == 'commuter' and group == 'Yes'")["flag_rate"].iloc[0])
    assert client.get("/fairness/latest", headers={"Authorization": f"Bearer {tokens['teacher']}"}).status_code == 403
    assert client.get("/fairness/latest").status_code == 401


@pytest.mark.db
def test_access_log_view_is_admin_only_and_filterable(seeded):
    client, tokens, _, conninfo = seeded
    teacher, admin = ({"Authorization": f"Bearer {tokens[w]}"} for w in ("teacher", "admin"))
    with psycopg.connect(conninfo, row_factory=dict_row) as conn:
        row = conn.execute("""SELECT s.section_id FROM core.sections s WHERE s.teacher_id = 'T001'
                              ORDER BY 1 LIMIT 1""").fetchone()
    client.get(f"/sections/{row['section_id']}/students", params={"week": 5}, headers=teacher)
    assert client.get("/audit/access", headers=teacher).status_code == 403
    log = client.get("/audit/access", params={"user_id": "T001", "days": 7}, headers=admin).json()
    assert log["entries"] and {e["user_id"] for e in log["entries"]} == {"T001"}
    (me,) = log["summary"]
    assert me["user_id"] == "T001" and me["reads"] == len(log["entries"]) and me["role"] == "teacher"
    assert client.get("/audit/access", params={"student_key": "nobody"}, headers=admin).json()["entries"] == []


# --- privileges ------------------------------------------------------------------------------------------------

needs_roles = pytest.mark.skipif(not (settings.db_api_password and settings.db_audit_password),
                                 reason="DB_API_PASSWORD / DB_AUDIT_PASSWORD not set")


def can(conninfo, sql):
    try:
        with psycopg.connect(conninfo) as conn:
            conn.execute(sql)
        return True
    except psycopg.errors.InsufficientPrivilege:
        return False


@pytest.mark.db
@needs_roles
def test_api_role_cannot_read_demographics_or_write_predictions(seeded):
    api = settings.api_conninfo(dbname=TEST_DB)
    assert can(api, "SELECT count(*) FROM ml.predictions")
    assert can(api, "SELECT count(*) FROM core.api_tokens")
    for denied in ["SELECT * FROM restricted.demographics", "SELECT * FROM restricted.student_id_map",
                   "SELECT * FROM ml.synthetic_truth", "SELECT * FROM raw.attendance",
                   "INSERT INTO ml.predictions (student_key) VALUES ('x')", "DELETE FROM ml.feedback",
                   "UPDATE core.api_tokens SET revoked_at = now()"]:
        assert not can(api, denied), denied


@pytest.mark.db
@needs_roles
def test_audit_role_reads_demographics_but_not_identities_or_tokens(seeded):
    audit = settings.audit_conninfo(dbname=TEST_DB)
    assert can(audit, "SELECT count(*) FROM restricted.demographics")
    for denied in ["SELECT * FROM restricted.student_id_map", "SELECT * FROM core.api_tokens",
                   "SELECT * FROM ml.synthetic_truth", "SELECT * FROM audit.access_log",
                   "DELETE FROM restricted.demographics"]:
        assert not can(audit, denied), denied


@pytest.mark.db
@needs_roles
def test_api_runs_under_the_restricted_role_and_still_works(seeded):
    _, tokens, _, _ = seeded
    # the fixture's client seeds as the owner; here the same endpoints run with the pool connected as the api role
    from fastapi.testclient import TestClient

    from api.main import create_app

    with TestClient(create_app(settings.api_conninfo(dbname=TEST_DB))) as c:
        h = {"Authorization": f"Bearer {tokens['teacher']}"}
        secs = c.get("/sections", headers=h).json()
        assert secs
        key = c.get(f"/sections/{secs[0]['section_id']}/students", params={"week": 6}, headers=h).json()
        assert key["students"]
        r = c.post("/feedback", headers=h, json={"student_key": key["students"][0]["student_key"],
                                                  "section_id": secs[0]["section_id"], "week": 6,
                                                  "verdict": "agree"})
        assert r.status_code == 201


# --- responsible-use guards --------------------------------------------------------------------------------------

SERVING_DIRS = ["api", "dashboard", "features", "ml"]
MAY_TOUCH_RESTRICTED = {"fairness.py", "mitigate.py", "fairness_report.py"}


def test_only_the_fairness_job_touches_the_restricted_schema():
    offenders = []
    for d in SERVING_DIRS:
        for f in (ROOT / d).rglob("*.py"):
            if f.name in MAY_TOUCH_RESTRICTED or "__pycache__" in f.parts:
                continue
            if re.search(r"restricted\.|\"restricted\"|'restricted'", f.read_text(encoding="utf-8")):
                offenders.append(str(f.relative_to(ROOT)))
    assert not offenders, f"these must not read demographics: {offenders}"
    assert not [f for f in (ROOT / "features").rglob("*.sql") if "restricted" in f.read_text(encoding="utf-8")]


def test_demographics_are_never_model_inputs():
    protected = {"gender", "age_band", "disability", "deprivation_band", "commuter", "age", "ethnicity"}
    assert not protected & set(FEATURES)
    assert not [f for f in FEATURES if any(p in f for p in ("gender", "disab", "depriv", "commut"))]
    for f in (ROOT / "ml" / "train.py", ROOT / "ml" / "train_classifier.py", ROOT / "ml" / "data.py",
              ROOT / "features" / "build_features.py"):
        assert not re.search(r"fetch_demographics|restricted|age_band|deprivation|commuter",
                             f.read_text(encoding="utf-8")), f.name


@pytest.mark.db
def test_no_lasting_risk_status_is_stored_on_students(seeded):
    _, _, _, conninfo = seeded
    with psycopg.connect(conninfo) as conn:
        cols = conn.execute("""SELECT table_schema || '.' || table_name || '.' || column_name FROM
                               information_schema.columns WHERE table_schema IN ('core', 'restricted')""").fetchall()
    suspicious = [c for (c,) in cols if re.search(r"risk|priority|probab|flag|^band$", c.split(".")[-1])]
    assert not suspicious, suspicious


@pytest.mark.db
def test_retention_expires_predictions_but_keeps_feedback(seeded, monkeypatch):
    client, tokens, _, conninfo = seeded
    h = {"Authorization": f"Bearer {tokens['teacher']}"}
    sec = client.get("/sections", headers=h).json()[0]["section_id"]
    key = client.get(f"/sections/{sec}/students", params={"week": 6}, headers=h).json()["students"][0]["student_key"]
    fid = client.post("/feedback", headers=h, json={"student_key": key, "section_id": sec, "week": 6,
                                                    "verdict": "agree"}).json()["feedback_id"]
    with psycopg.connect(conninfo) as conn:
        before = retention.plan(conn, keep_terms=0, current_version=VERSION, access_log_days=None)
        assert before["old_term_predictions"] > 0 and before["expired_terms"]
        dry = conn.execute("SELECT count(*) FROM ml.predictions").fetchone()[0]
        assert dry > 0                                                      # planning deletes nothing
        retention.apply(conn, keep_terms=0, current_version=VERSION, access_log_days=None)
        conn.commit()
        assert conn.execute("SELECT count(*) FROM ml.predictions").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM ml.explanations").fetchone()[0] == 0   # cascades
        kept = conn.execute("SELECT verdict, prediction_id FROM ml.feedback WHERE feedback_id = %s", [fid]).fetchone()
    assert kept == ("agree", None)                    # the teacher's record survives, link cleared


def test_retention_defaults_are_conservative():
    assert retention.DEFAULT_KEEP_TERMS >= 1
    assert "--apply" in Path(retention.__file__).read_text(encoding="utf-8")   # deleting is opt-in
