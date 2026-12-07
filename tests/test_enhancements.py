"""Phase 10: interventions with planted effects, quiz topics, effectiveness estimation, study suggestions."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import pytest
from streamlit.testing.v1 import AppTest

from etl.generate_synthetic import (
    ACTIONS,
    N_TOPICS,
    REVIEW_WEEKS,
    SUBJECT_TOPICS,
    SUBJECTS,
    Params,
    generate,
    intervention_truth,
    write_run,
)
from etl.load_synthetic import load_batch
from features.build_features import FEATURES, build
from ml import effectiveness as ef
from ml import predict as predict_mod
from ml import study
from tests.conftest import VERSION

DASH = Path(__file__).resolve().parents[1] / "dashboard"
sys.path.insert(0, str(DASH))
import api_client  # noqa: E402
import common  # noqa: E402

START = pd.Timestamp("2035-09-03").date()
TERM = "2035-T1"


def params(**kw):
    return Params(students=kw.pop("students", 700), seed=kw.pop("seed", 5), term=TERM, start_date=START, mess=False,
                  **kw)


# --- generator (no DB) -------------------------------------------------------------------------------------------


def test_features_off_adds_no_tables_and_topics_only_change_quizzes():
    base = generate(params(students=300))
    assert not {"interventions", "assessment_topics", "topic_truth", "intervention_truth"} & set(base)
    with_topics = generate(params(students=300, topics=True))
    assert {"assessment_topics", "topic_truth"} <= set(with_topics)
    for name in ["attendance", "activity", "submissions"]:           # topics change quiz marks only
        pd.testing.assert_frame_equal(base[name], with_topics[name])
    def quiz_scores(tb):
        return tb["assessments"].query("type == 'quiz'")["score"].to_numpy()

    assert not np.array_equal(quiz_scores(base), quiz_scores(with_topics))


def test_topic_catalogue_and_strengths_drive_quiz_marks():
    t = generate(params(students=400, topics=True))
    topics = t["assessment_topics"]
    assert len(topics) == len(SUBJECTS) * 12 and set(topics["subject_id"]) == {s[0] for s in SUBJECTS}
    for subject, names in SUBJECT_TOPICS.items():
        assert len(names) == N_TOPICS and set(topics[topics["subject_id"] == subject]["topic"]) == set(names)
    q = (t["assessments"].query("type == 'quiz'").merge(t["sections"][["section_id", "subject_id"]])
         .merge(topics, on=["subject_id", "assessment_id"]).merge(t["topic_truth"], on=["student_id", "section_id",
                                                                                         "topic"]))
    q["pct"] = q["score"] / q["max_score"]
    q["pct_vs_student"] = q["pct"] - q.groupby(["student_id", "section_id"])["pct"].transform("mean")
    assert q["pct_vs_student"].corr(q["topic_aff"]) > 0.3               # hidden topic strength shows in the marks


def test_interventions_follow_the_design():
    p = params(interventions=True)
    t = generate(p)
    iv, n_enrol = t["interventions"], len(t["enrolments"])
    assert 0.10 < len(iv) / n_enrol < 0.25
    assert set(iv["action"]) == set(ACTIONS) and set(iv["week"]) == set(REVIEW_WEEKS)
    assert not iv.duplicated(["student_id", "section_id"]).any()            # first action only
    twin = generate(replace(p, intervention_effect=0.0))
    pd.testing.assert_frame_equal(iv, twin["interventions"])               # same people, same actions, same timing
    # the world is identical until the action happens: attendance before the first review week matches exactly
    cutoff = pd.Timestamp(START) + pd.Timedelta(weeks=REVIEW_WEEKS[0] - 1)

    def before_first_review(tb):
        return tb["attendance"][tb["attendance"]["class_date"] < cutoff]

    pd.testing.assert_frame_equal(before_first_review(t), before_first_review(twin))


def test_help_goes_to_students_who_look_worse_off():
    t = generate(params(interventions=True, intervention_effect=0.0))     # no effect: pure selection
    key = ["student_id", "section_id"]
    marks = t["outcomes"].merge(t["interventions"][key].assign(treated=True), on=key, how="left")
    marks["treated"] = marks["treated"].fillna(False).astype(bool)
    gap = marks[marks["treated"]]["final_mark"].mean() - marks[~marks["treated"]]["final_mark"].mean()
    assert gap < -10                                                       # confounded: the naive comparison is far off


def test_planted_effects_have_the_designed_pattern():
    p = params(students=900, interventions=True, truth_replicates=4)
    tables = generate(p)
    truth = intervention_truth(p, tables).dropna(subset=["true_effect_mark"])
    by = truth.pivot_table(index="action", columns="hidden_cause", values="true_effect_mark", aggfunc="mean")
    assert truth["true_effect_mark"].mean() > 1.0                          # actions help on average
    assert by.loc["tutoring", "content"] > by.loc["tutoring", "none"] + 1.5
    assert by.loc["deadline_planning", "time_management"] > by.loc["deadline_planning", "none"] + 2
    assert by.loc["wellbeing_checkin", "shock"] > by.loc["wellbeing_checkin", "none"] + 2
    assert by.loc["personal_checkin", "disengagement"] > by.loc["personal_checkin", "none"] + 1


# --- study suggestions (no DB) ---------------------------------------------------------------------------------------


def quiz_frame(rows):
    return pd.DataFrame(rows, columns=["student_key", "topic", "pct"])


def test_weak_topics_need_repeated_evidence_and_a_gap():
    rows = []
    for s in ["a", "b", "c", "d"]:                       # classmates are fine on every topic
        rows += [(s, t, 0.7) for t in ["T1", "T2", "T3"] for _ in range(2)]
    rows = [r for r in rows if r[0] != "a"] + [("a", "T1", 0.7), ("a", "T1", 0.72), ("a", "T2", 0.7), ("a", "T2", 0.68),
                                               ("a", "T3", 0.2), ("a", "T3", 0.25)]
    res = study.topic_table(quiz_frame(rows), "a")
    weak = study.weak_topics(res)
    assert [w.topic for w in weak] == ["T3"] and weak[0].gap < -0.2 and weak[0].student_mean < weak[0].class_mean
    # a single poor quiz is not a pattern
    one = [r for r in rows if not (r[0] == "a" and r[1] == "T3")] + [("a", "T3", 0.1)]
    assert study.weak_topics(study.topic_table(quiz_frame(one), "a")) == []
    assert study.topic_table(quiz_frame(rows), "nobody") == []


def test_students_weak_everywhere_get_no_relative_weak_topic():
    rows = [(s, t, 0.3 if s == "a" else 0.8) for s in ["a", "b", "c"] for t in ["T1", "T2"] for _ in range(3)]
    assert study.weak_topics(study.topic_table(quiz_frame(rows), "a")) == []   # low overall, not topic-specific


def test_resources_have_a_fallback():
    assert len(study.resources_for("MATH101", "Limits")) == 3
    assert study.resources_for("MATH101", "No such topic") == study.GENERIC


# --- effectiveness estimator (no DB) ---------------------------------------------------------------------------


def synthetic_frame(n=4000, effect=4.0, hidden=0.0, seed=0):
    """Treatment depends on observed `score_mean` (and a hidden trait if hidden > 0); outcome has a true effect."""
    rng = np.random.default_rng(seed)
    obs, unseen = rng.normal(size=n), rng.normal(size=n)
    need = -obs - hidden * unseen
    treated = rng.random(n) < 1 / (1 + np.exp(-(2.0 * need - 2.2)))
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    X["score_mean"] = obs
    mark = 60 + 12 * obs + 6 * hidden * unseen + effect * treated + rng.normal(0, 4, n)
    rows = X.assign(student_key=[f"s{i}" for i in range(n)], section_id="x", week=5, term="t", subject_id="s",
                    treated=treated, act_week=np.where(treated, 5.0, np.nan),
                    action=np.where(treated, "tutoring", None), final_mark=mark, at_risk_pct=0.0, risk_change=0.0,
                    profile="Not flagged")
    return ef.Frame(rows, [5], pd.DataFrame(columns=["student_key", "section_id", "week", "prob"]))


def effect_any(frame):
    res, diag = ef.analyse(frame)
    r = res[(res["action"] == "any") & (res["profile"] == "All") & (res["outcome"] == "final_mark")].iloc[0]
    return r, diag["any"]


def test_matching_recovers_an_effect_when_selection_uses_observed_features():
    r, d = effect_any(synthetic_frame(hidden=0.0))
    assert r["naive"] < -10                                   # help goes to weaker students
    assert abs(r["estimate"] - 4.0) < 1.5                      # close to the true +4 ...
    assert abs(r["estimate"] - 4.0) < 0.1 * abs(r["naive"] - 4.0)   # ... removing over 90% of the naive bias
    assert abs(d["balance"]["after"].abs().max()) < 0.15 < abs(d["balance"]["before"]).max()


def test_unmeasured_confounding_leaves_bias_that_matching_cannot_remove():
    r, _ = effect_any(synthetic_frame(hidden=1.0))
    assert r["estimate"] < 4.0 - 1.0 and r["ci_high"] < 4.0   # biased downward even with perfect observed balance
    assert ef.CAVEAT.startswith("Associational, not causal")


def test_estimator_needs_enough_pairs():
    est = ef.estimate(pd.DataFrame({"final_mark": [1.0] * 6}), pd.DataFrame({"t": [0, 1, 2], "c": [3, 4, 5]}),
                      "final_mark")
    assert est["estimate"] is None and est["n_pairs"] == 3


# --- integration: a generated term with actions and topics, end to end ----------------------------------------


@pytest.fixture(scope="module")
def enhanced(seeded, tmp_path_factory, monkeypatch_module):
    client, tokens, _, conninfo = seeded
    run, _ = write_run(params(students=600, interventions=True, topics=True, truth_replicates=3),
                       tmp_path_factory.mktemp("enh"))
    assert load_batch(run, conninfo=conninfo, report_dir=None)["status"] == "succeeded"
    monkeypatch_module.setattr(predict_mod, "ARTIFACTS", client.app.state.test_artifacts)
    with psycopg.connect(conninfo) as conn:
        build(conn, [TERM])
        predict_mod.predict(conn, VERSION, [TERM], list(range(1, 17)))
        conn.commit()
    return client, tokens, conninfo, run


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as mp:
        yield mp


def q(conninfo, sql, params=None):
    with psycopg.connect(conninfo) as conn:
        return conn.execute(sql, params).fetchall()


@pytest.mark.db
def test_loader_ingests_actions_topics_and_answer_keys_idempotently(enhanced):
    _, _, conninfo, run = enhanced
    n_actions = len(pd.read_csv(run / "interventions.csv"))
    def count():
        return q(conninfo, """
            SELECT (SELECT count(*) FROM ml.interventions i JOIN core.sections s USING (section_id)
                    WHERE s.term = %s AND i.simulated),
                   (SELECT count(*) FROM core.assessment_topics),
                   (SELECT count(*) FROM ml.intervention_truth), (SELECT count(*) FROM ml.topic_truth)""", [TERM])[0]

    first = count()
    assert first[0] == n_actions and first[1] == len(SUBJECTS) * 12 and first[2] == n_actions and first[3] > 0
    assert load_batch(run, conninfo=conninfo, report_dir=None)["status"] == "succeeded"
    assert count() == first                                                # reload replaces, never duplicates


@pytest.mark.db
def test_effectiveness_end_to_end_and_api(enhanced):
    client, tokens, conninfo, _ = enhanced
    with psycopg.connect(conninfo) as conn:
        frame = ef.load_frame(conn, TERM, VERSION)
        results, diag = ef.analyse(frame)
        run_id = ef.write_results(conn, TERM, VERSION, results)
        run_id2 = ef.write_results(conn, TERM, VERSION, results)           # replaces the previous run
        conn.commit()
        truth = ef.planted_truth(conn, TERM)
    assert frame.rows["treated"].sum() == len(truth) and set(diag) >= {"any", "tutoring"}
    assert diag["any"]["balance"]["after"].abs().max() < diag["any"]["balance"]["before"].abs().max()
    assert q(conninfo, "SELECT count(DISTINCT run_id) FROM ml.intervention_effects WHERE term = %s", [TERM]) == [(1,)]
    assert run_id and run_id2

    h = {"Authorization": f"Bearer {tokens['teacher']}"}
    body = client.get("/effectiveness", params={"term": TERM, "profile": "Content struggle"}, headers=h).json()
    assert body["evidence_quality"] == "low" and "Weak evidence" in body["how_to_read"]
    assert body["caveat"].startswith("Associational, not causal")
    assert {r["profile"] for r in body["rows"]} <= {"All", "Content struggle"}
    assert {"final_mark", "fail_or_withdraw_pct", "risk_change"} >= {r["outcome"] for r in body["rows"]}
    assert "at_risk" not in str(body)
    assert client.get("/effectiveness").status_code == 401
    assert "intervention_truth" not in str(body) and "true_effect" not in str(body)   # the answer key never leaks


@pytest.mark.db
def test_study_suggestions_find_the_planted_weak_topics_and_respect_scoping(enhanced):
    client, tokens, conninfo, _ = enhanced
    teacher = q(conninfo, "SELECT teacher_id FROM core.sections WHERE term = %s ORDER BY 1 LIMIT 1", [TERM])[0][0]
    other = q(conninfo, "SELECT teacher_id FROM core.sections WHERE term = %s AND teacher_id <> %s ORDER BY 1 LIMIT 1",
              [TERM, teacher])[0][0]
    with psycopg.connect(conninfo) as conn:
        from api.auth import issue

        tok, tok2 = issue(conn, teacher), issue(conn, other)
        conn.commit()

    def H(token):
        return {"Authorization": f"Bearer {token}"}

    sec = q(conninfo, "SELECT section_id, subject_id FROM core.sections WHERE term = %s AND teacher_id = %s LIMIT 1",
            [TERM, teacher])[0]
    keys = [k for (k,) in q(conninfo, "SELECT student_key FROM core.enrolments WHERE section_id = %s", [sec[0]])]
    truth = pd.DataFrame(q(conninfo, "SELECT student_key, topic, topic_aff FROM ml.topic_truth WHERE section_id = %s",
                           [sec[0]]), columns=["student_key", "topic", "aff"])
    hits = total = 0
    for k in keys:
        r = client.get(f"/students/{k}/study-suggestions", params={"subject": sec[1], "week": 14}, headers=H(tok))
        assert r.status_code == 200
        s = r.json()["sections"][0]
        assert s["topics_available"]
        true_two = set(truth[truth["student_key"] == k].sort_values("aff")["topic"].head(2))
        for w in s["weak_topics"]:
            total += 1
            hits += w["topic"] in true_two
            assert w["resources"] and w["n_quizzes"] >= study.MIN_QUIZZES and w["student_mean"] < w["class_mean"]
    assert total > 20 and hits / total > 0.6                               # chance is 40%
    early = client.get(f"/students/{keys[0]}/study-suggestions", params={"subject": sec[1], "week": 5},
                       headers=H(tok)).json()["sections"][0]
    assert early["weak_topics"] == []                                      # one quiz per topic: nothing yet
    assert client.get(f"/students/{keys[0]}/study-suggestions", headers=H(tok2)).status_code == 404   # not theirs


@pytest.mark.db
def test_dashboard_shows_trajectory_study_and_comparison_panels(enhanced):
    client, tokens, conninfo, _ = enhanced
    with psycopg.connect(conninfo) as conn:
        from api.auth import issue

        row = conn.execute("""
            SELECT i.student_key, s.subject_id, s.teacher_id FROM ml.interventions i
            JOIN core.sections s USING (section_id)
            JOIN ml.predictions p ON p.student_key = i.student_key AND p.section_id = i.section_id AND p.week = 12
            WHERE s.term = %s AND i.simulated AND p.band <> 'Low' ORDER BY i.student_key LIMIT 1""", [TERM]).fetchone()
        token = issue(conn, row[2])
        conn.commit()
    api_client.client_factory = lambda: client
    api_client.reset()
    common._cached.clear()
    at = AppTest.from_file(str(DASH / "pages/2_Student_Detail.py"), default_timeout=90)
    me = client.get("/me", headers={"Authorization": f"Bearer {token}"}).json()
    for k, v in dict(token=token, me=me, term=TERM, week=14, student_key=row[0], subject_id=row[1]).items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    subs = [s.value for s in at.subheader]
    assert "Risk over the term" in subs and "Study suggestions to share" in subs
    assert len(at.get("plotly_chart")) == 2                                 # trajectory + week-by-week
    assert any("Come and see me" in t.value for t in at.text_area)          # a draft for the teacher; nothing sent
    assert any(e.label.startswith("How outcomes compared") for e in at.expander)
    assert any("Weak evidence" in e.value for e in at.error)
    api_client.client_factory = api_client._default_client
    api_client.reset()
