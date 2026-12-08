"""Phase 7: Streamlit pages run headless (AppTest) against the seeded API, in-process."""

import json
import re
import sys
from pathlib import Path

import httpx
import psycopg
import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import TERM

DASH = Path(__file__).resolve().parents[1] / "dashboard"
sys.path.insert(0, str(DASH))
import api_client  # noqa: E402
import common  # noqa: E402

pytestmark = pytest.mark.db


@pytest.fixture(scope="module")
def dash(seeded, tmp_path_factory):
    client, tokens, _, conninfo = seeded
    api_client.client_factory = lambda: client
    api_client.reset()
    users = {}
    for who in ["teacher", "advisor", "admin"]:
        me = client.get("/me", headers={"Authorization": f"Bearer {tokens[who]}"}).json()
        users[who] = {**me, "token": tokens[who]}
    yield users, conninfo
    api_client.client_factory = api_client._default_client
    api_client.reset()


def run(page: str, user: dict | None, week: int = 16, **state) -> AppTest:
    common._cached.clear()
    at = AppTest.from_file(str(DASH / page), default_timeout=60)
    if user:
        at.session_state["token"] = user["token"]
        at.session_state["me"] = {k: user[k] for k in ("user_id", "name", "role")}
        at.session_state["term"] = TERM
        at.session_state["week"] = week
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_login_lists_demo_users(dash, tmp_path, monkeypatch):
    users, _ = dash
    f = tmp_path / "tokens.json"
    f.write_text(json.dumps([{**users["teacher"], "label": "demo"}]))
    monkeypatch.setattr(common, "DEMO_TOKENS", f)
    at = run("Home.py", None)
    assert at.title[0].value == "LearnPulse"
    assert users["teacher"]["name"] in at.radio[0].options[0]


def test_home_lists_only_flagged_students_for_the_teachers_sections(dash):
    users, conninfo = dash
    at = run("Home.py", users["teacher"], week=8)
    table = at.dataframe[0].value
    assert set(table["Priority"]) <= {"High", "Medium"} and len(table) > 0
    with psycopg.connect(conninfo) as conn:
        n = conn.execute("""SELECT count(*) FROM ml.predictions p JOIN core.sections s USING (section_id)
                            WHERE s.teacher_id = %s AND p.week = 8 AND p.band <> 'Low'""",
                         [users["teacher"]["user_id"]]).fetchone()[0]
    assert len(table) == n
    metrics = {m.label: m.value for m in at.metric}
    assert int(metrics["High priority"]) + int(metrics["Medium priority"]) == n


def test_student_detail_shows_priority_and_stored_reasons(dash):
    users, conninfo = dash
    with psycopg.connect(conninfo) as conn:
        key, sec, subject = conn.execute("""
            SELECT p.student_key, p.section_id, s.subject_id FROM ml.predictions p JOIN core.sections s
            USING (section_id) WHERE s.teacher_id = %s AND p.week = 7 AND p.band = 'High' LIMIT 1""",
                                         [users["teacher"]["user_id"]]).fetchone()
        reasons = [r for (r,) in conn.execute("""
            SELECT e.reason FROM ml.explanations e JOIN ml.predictions p USING (prediction_id)
            WHERE p.student_key = %s AND p.section_id = %s AND p.week = 7 ORDER BY e.direction DESC, e.rank""",
                                              [key, sec])]
    at = run("pages/2_Student_Detail.py", users["teacher"], week=7, student_key=key, subject_id=subject)
    shown = [m.value[2:] for m in at.markdown if m.value.startswith("- ")]
    assert shown == reasons
    assert any("High priority" in m.value for m in at.markdown)
    assert len(at.get("plotly_chart")) == 2          # risk trajectory + week-by-week


def test_student_outside_teachers_sections_is_not_shown(dash):
    users, conninfo = dash
    with psycopg.connect(conninfo) as conn:
        (key,) = conn.execute("""
            SELECT e.student_key FROM core.enrolments e WHERE NOT EXISTS (
                SELECT 1 FROM core.enrolments x JOIN core.sections s USING (section_id)
                WHERE x.student_key = e.student_key AND s.teacher_id = %s) LIMIT 1""",
                              [users["teacher"]["user_id"]]).fetchone()
    at = run("pages/2_Student_Detail.py", users["teacher"], student_key=key)
    assert [w.value for w in at.warning] == ["Student not found in your sections"]


def test_subject_trends_flags_the_planted_hard_week(dash):
    users, conninfo = dash
    at = run("pages/3_Subject_Trends.py", users["advisor"])
    with psycopg.connect(conninfo) as conn:
        truth = dict(conn.execute("SELECT DISTINCT subject_id, hard_week FROM ml.synthetic_truth").fetchall())
    for subject in [s for s in truth][:3]:
        next(s for s in at.selectbox if s.label == "Subject").set_value(subject).run()
        assert not at.exception
        weeks = [int(w) for e in at.error for w in re.findall(r"week (\d+)", e.value)]
        assert weeks == [truth[subject]], subject


def test_model_health_is_admin_only(dash):
    users, _ = dash
    assert [i.value for i in run("pages/4_Model_Health.py", users["teacher"]).info] == \
        ["This page is for administrators."]
    at = run("pages/4_Model_Health.py", users["admin"])
    assert at.dataframe[0].value.shape[0] >= 1


def test_api_down_shows_a_message_not_a_crash(dash, monkeypatch):
    users, _ = dash

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(down)) as dead:
        monkeypatch.setattr(api_client, "client_factory", lambda: dead)
        api_client.reset()
        try:
            at = run("Home.py", users["teacher"])
            assert any("API unreachable" in e.value for e in at.error)
        finally:
            api_client.reset()


@pytest.mark.parametrize(
    ("url", "trust_env"),
    [
        ("http://localhost:8010", False),
        ("http://127.0.0.1:8010", False),
        ("http://[::1]:8010", False),
        ("https://api.example.test", True),
    ],
)
def test_api_client_bypasses_proxy_only_for_loopback(monkeypatch, url, trust_env):
    monkeypatch.setattr(api_client, "API_URL", url)
    monkeypatch.setattr(api_client.httpx, "Client", lambda **kwargs: kwargs)
    assert api_client._default_client() == {"base_url": url, "timeout": 15, "trust_env": trust_env}


def test_wording_guide_no_labelling_language():
    for path in [*DASH.glob("*.py"), *DASH.glob("pages/*.py")]:
        text = path.read_text(encoding="utf-8").lower()
        assert not re.search(r"at[- ]risk|risky student|weak student|failing student", text), path.name


def test_suggestions_feedback_and_actions_round_trip(dash):
    users, conninfo = dash
    with psycopg.connect(conninfo) as conn:
        key, subject = conn.execute("""
            SELECT p.student_key, s.subject_id FROM ml.predictions p JOIN core.sections s USING (section_id)
            WHERE s.teacher_id = %s AND p.week = 6 AND p.band = 'High' ORDER BY p.prob DESC LIMIT 1""",
                                    [users["teacher"]["user_id"]]).fetchone()
    at = run("pages/2_Student_Detail.py", users["teacher"], week=6, student_key=key, subject_id=subject)
    assert "Suggested next steps" in [s.value for s in at.subheader]
    log_buttons = [b for b in at.button if b.label == "Log as done"]
    assert log_buttons
    log_buttons[0].click().run()
    assert not at.exception and at.success[0].value.startswith("Logged:")
    at.radio[0].set_value("already_aware")
    next(b for b in at.button if b.label == "Save feedback").click().run()
    assert not at.exception and at.success[0].value == "Feedback saved, thank you"
    history = at.dataframe[0].value
    assert {"Feedback", "Action"} <= set(history["Type"]) and "Already aware" in set(history["What"])
    with psycopg.connect(conninfo) as conn:
        assert conn.execute("SELECT verdict FROM ml.feedback WHERE student_key = %s AND NOT simulated"
                            " ORDER BY feedback_id DESC LIMIT 1", [key]).fetchone() == ("already_aware",)


def test_bias_monitoring_and_access_log_pages_are_admin_only_and_render(dash):
    from ml import fairness as fa

    users, conninfo = dash
    with psycopg.connect(conninfo) as conn:
        fa.write_run(conn, fa.monitor(conn, TERM, "api-test", boot=40))
        conn.commit()
    for page in ("pages/5_Bias_Monitoring.py", "pages/6_Access_Log.py"):
        teacher = run(page, users["teacher"])
        assert [i.value for i in teacher.info] == ["This page is for administrators."]
        assert not teacher.dataframe and not teacher.get("plotly_chart")    # nothing leaks to non-admins

    bias = run("pages/5_Bias_Monitoring.py", users["admin"])
    assert any(TERM in o for s in bias.selectbox for o in s.options)
    assert [r.label for r in bias.radio][0] == "Attribute" and "Commuter" in bias.radio[0].options
    assert bias.dataframe and len(bias.get("plotly_chart")) >= 3          # group chart, gap chart, proxy chart
    assert any("never model inputs" in c.value for c in bias.caption)
    assert not {"Student", "student_key"} & set(bias.dataframe[0].value.columns)   # aggregates only
    run("Home.py", users["teacher"])                                # a student-level read to audit
    log = run("pages/6_Access_Log.py", users["admin"])
    reads = next(m for m in log.metric if m.label == "Reads")
    assert int(reads.value.replace(",", "")) > 0 and len(log.dataframe) == 2
    assert {"User", "Reads"} <= set(log.dataframe[0].value.columns)
