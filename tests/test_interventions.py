"""Phase 8: profiles, playbook, feedback and interventions."""

import re
import shutil

import numpy as np
import pandas as pd
import psycopg
import pytest
import yaml
from psycopg.rows import dict_row

from ml import cluster_profiles as cp
from ml import playbook
from ml.playbook import Reason, recommend
from tests.conftest import TERM, VERSION

LABELLING = r"at[- ]risk|lazy|weak student|failing student|problem student"


# --- playbook (no DB) ----------------------------------------------------------------------------


def test_playbook_is_valid_and_kind():
    pb = playbook.load()
    used = {a for r in pb["rules"] + [pb["fallback"]] for a in r["suggest"]}
    assert used <= set(pb["actions"])
    text = playbook.PLAYBOOK_FILE.read_text(encoding="utf-8").lower()
    assert not re.search(LABELLING, "\n".join(x for x in text.splitlines() if not x.lstrip().startswith("#")))


def test_fallback_guarantees_a_suggestion():
    out = recommend([], None, "Medium")
    assert len(out) == 1 and out[0]["action"] == "personal_checkin" and "Medium" in out[0]["because"]


def test_top_reason_drives_suggestion_and_because_quotes_it():
    out = recommend([Reason("lateness", 1, "3 of 3 assignments submitted late")], None, "Medium")
    assert out[0]["action"] == "deadline_planning"
    assert out[0]["because"] == "3 of 3 assignments submitted late"


def test_profile_adds_to_reasons():
    reasons = [Reason("score_level", 1, "Average mark so far 35%")]
    plain = [s["action"] for s in recommend(reasons, None, "Medium")]
    with_profile = [s["action"] for s in recommend(reasons, "Time management", "Medium", 0.9)]
    assert "deadline_planning" not in plain and "deadline_planning" in with_profile
    sudden = recommend([Reason("activity", 1, "No online activity for 20 days")], "Sudden drop", "High", 0.9)
    assert sudden[0]["action"] in {"wellbeing_checkin", "personal_checkin"}
    assert "wellbeing_checkin" in [s["action"] for s in sudden]


def test_playbook_edits_apply_without_restart(tmp_path):
    f = tmp_path / "playbook.yaml"
    shutil.copy(playbook.PLAYBOOK_FILE, f)
    reasons = [Reason("lateness", 1, "late")]
    assert recommend(reasons, None, "Medium", playbook=playbook.load(f))[0]["action"] == "deadline_planning"
    pb = yaml.safe_load(f.read_text(encoding="utf-8"))
    next(r for r in pb["rules"] if r["when"].get("factor") == "lateness")["suggest"] = ["peer_study_group"]
    f.write_text(yaml.safe_dump(pb), encoding="utf-8")
    import os
    os.utime(f, (os.path.getatime(f), os.path.getmtime(f) + 5))  # make sure the mtime changes
    assert recommend(reasons, None, "Medium", playbook=playbook.load(f))[0]["action"] == "peer_study_group"


# --- profiles (no DB) -------------------------------------------------------------------------------


def test_profile_model_uses_all_four_names_and_soft_confidence():
    rng = np.random.default_rng(0)
    centres = {"marks": (3, 0, 0, 0, 0.5, 0.3), "work": (0.5, 0, 1.5, 0, 0.5, 0.3),
               "engage": (0.3, 1.5, 0, -0.1, 1.0, 1.0), "sudden": (0.2, 2.0, 0.4, -0.05, 3.2, 1.6)}
    X = pd.concat([pd.DataFrame(rng.normal(c, 0.15, (200, 6)), columns=cp.SPACE) for c in centres.values()])
    model = cp.fit(X)
    assert sorted(model.names) == sorted(cp.PROFILES)
    names, conf = model.assign(X)
    assert ((conf > 0) & (conf <= 1)).all()
    by_block = pd.Series(names).groupby(np.repeat(list(centres), 200)).agg(lambda s: s.mode()[0])
    assert by_block.to_dict() == {"marks": "Content struggle", "work": "Time management", "engage": "Disengaging",
                                  "sudden": "Sudden drop"}


# --- API + DB --------------------------------------------------------------------------------------------

db_only = pytest.mark.db


def H(tokens, who):
    return {"Authorization": f"Bearer {tokens[who]}"}


def q(conninfo, sql, params=None):
    with psycopg.connect(conninfo, row_factory=dict_row) as conn:
        return conn.execute(sql, params).fetchall()


def own(conninfo, teacher="T001", band=None, week=8):
    extra = "AND p.band = %(band)s" if band else ""
    return q(conninfo, f"""
        SELECT p.student_key, p.section_id, s.subject_id FROM ml.predictions p JOIN core.sections s USING (section_id)
        WHERE s.teacher_id = %(t)s AND p.week = %(w)s AND p.model_version = %(v)s {extra}
        ORDER BY p.prob DESC LIMIT 1""", {"t": teacher, "w": week, "v": VERSION, "band": band})[0]


@db_only
def test_every_flagged_student_has_a_suggestion_with_a_reason(seeded):
    client, tokens, _, conninfo = seeded
    flagged = q(conninfo, """
        SELECT p.prediction_id, p.band, pr.profile, pr.confidence,
               coalesce(json_agg(json_build_array(e.factor, e.rank, e.reason) ORDER BY e.rank)
                        FILTER (WHERE e.direction = 'risk'), '[]') AS reasons
        FROM ml.predictions p LEFT JOIN ml.profiles pr USING (prediction_id)
        LEFT JOIN ml.explanations e USING (prediction_id)
        WHERE p.band <> 'Low' AND p.model_version = %s GROUP BY 1, 2, 3, 4""", [VERSION])
    assert len(flagged) > 100 and all(f["profile"] for f in flagged)   # profiles stored for every flagged row
    for f in flagged:
        out = recommend([Reason(*r) for r in f["reasons"]], f["profile"], f["band"], f["confidence"])
        assert out and all(s["because"].strip() for s in out), f
    row = own(conninfo, band="High")
    r = client.get(f"/students/{row['student_key']}/recommendations",
                   params={"week": 8, "subject": row["subject_id"]}, headers=H(tokens, "teacher")).json()
    (sec,) = r["sections"]
    assert sec["support_priority"] == "High" and sec["profile"] in cp.PROFILES and sec["suggestions"]


@db_only
def test_low_priority_gets_no_suggestions(seeded):
    client, tokens, _, conninfo = seeded
    row = own(conninfo, band="Low")
    sec = client.get(f"/students/{row['student_key']}/recommendations",
                     params={"week": 8, "subject": row["subject_id"]}, headers=H(tokens, "teacher")).json()
    assert sec["sections"][0]["suggestions"] == [] and sec["sections"][0]["profile"] is None


@db_only
def test_feedback_round_trip_and_scoping(seeded):
    client, tokens, _, conninfo = seeded
    row = own(conninfo, band="High")
    body = {"student_key": row["student_key"], "section_id": row["section_id"], "week": 8, "verdict": "disagree",
            "note": "Doing fine in class"}
    r = client.post("/feedback", json=body, headers=H(tokens, "teacher"))
    assert r.status_code == 201 and r.json()["support_priority"] == "High" and r.json()["teacher_id"] == "T001"
    assert client.post("/feedback", json=body, headers=H(tokens, "teacher2")).status_code == 403
    assert client.post("/feedback", json={**body, "verdict": "maybe"}, headers=H(tokens, "teacher")).status_code == 422
    assert client.post("/feedback", json={**body, "student_key": "nobody"},
                       headers=H(tokens, "teacher")).status_code == 404

    lst = client.get(f"/sections/{row['section_id']}/students", params={"week": 8}, headers=H(tokens, "teacher"))
    me = next(s for s in lst.json()["students"] if s["student_key"] == row["student_key"])
    assert me["review_status"] == "disagree" and me["last_review_week"] == 8
    earlier = client.get(f"/sections/{row['section_id']}/students", params={"week": 7}, headers=H(tokens, "teacher"))
    assert next(s for s in earlier.json()["students"]
                if s["student_key"] == row["student_key"])["review_status"] is None   # replay respects time

    summary = client.get("/model/feedback", params={"term": TERM}, headers=H(tokens, "admin")).json()
    assert summary["n"] >= 1 and any(c["note"] == "Doing fine in class" for c in summary["disagree_cases"])
    assert client.get("/model/feedback", headers=H(tokens, "teacher")).status_code == 403


@db_only
def test_intervention_round_trip(seeded):
    client, tokens, _, conninfo = seeded
    row = own(conninfo, band="Medium")
    body = {"student_key": row["student_key"], "section_id": row["section_id"], "week": 8, "action": "tutoring",
            "action_date": "2032-10-29", "note": "Booked office hours"}
    r = client.post("/interventions", json=body, headers=H(tokens, "teacher"))
    assert r.status_code == 201 and r.json()["action_title"] == "Tutoring or office hours"
    assert client.post("/interventions", json={**body, "action": "detention"},
                       headers=H(tokens, "teacher")).status_code == 422
    hist = client.get(f"/students/{row['student_key']}/history", params={"subject": row["subject_id"]},
                      headers=H(tokens, "teacher")).json()["sections"][0]
    assert hist["interventions"][0]["note"] == "Booked office hours"
    lst = client.get(f"/sections/{row['section_id']}/students", params={"week": 8}, headers=H(tokens, "teacher"))
    assert next(s for s in lst.json()["students"] if s["student_key"] == row["student_key"])["actions_logged"] >= 1


@db_only
def test_feedback_survives_recomputed_predictions(seeded, monkeypatch):
    client, tokens, _, conninfo = seeded
    row = own(conninfo, band="High", week=9)
    fid = client.post("/feedback", json={"student_key": row["student_key"], "section_id": row["section_id"],
                                         "week": 9, "verdict": "agree"}, headers=H(tokens, "teacher")).json()
    from ml import predict as predict_mod

    monkeypatch.setattr(predict_mod, "ARTIFACTS", client.app.state.test_artifacts)
    with psycopg.connect(conninfo) as conn:
        predict_mod.predict(conn, VERSION, [TERM], [9])
        conn.commit()
    kept = q(conninfo, "SELECT verdict, prediction_id FROM ml.feedback WHERE feedback_id = %s", [fid["feedback_id"]])
    assert kept == [{"verdict": "agree", "prediction_id": None}]   # kept; link cleared, not cascaded


@db_only
def test_simulated_feedback_agrees_more_with_true_risk(seeded):
    _, _, _, conninfo = seeded
    from ml.simulate_feedback import simulate

    with psycopg.connect(conninfo) as conn:
        n_fb, n_act = simulate(conn, [TERM], VERSION, seed=1)
        again = simulate(conn, [TERM], VERSION, seed=1)
        conn.commit()
    assert n_fb > 0 and n_act > 0 and again == (n_fb, n_act)   # re-running replaces, doesn't add
    rates = q(conninfo, """
        SELECT l.at_risk, avg((f.verdict IN ('agree', 'already_aware'))::int) AS agree
        FROM ml.feedback f JOIN features.labels l USING (student_key, section_id)
        WHERE f.simulated GROUP BY 1""")
    by = {r["at_risk"]: float(r["agree"]) for r in rates}
    assert by[True] > by[False] + 0.3
