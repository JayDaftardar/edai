"""Phase 0 smoke tests: the database is reachable and the schema is applied."""

import psycopg
import pytest

from config import settings

pytestmark = pytest.mark.db

# Every brief indicator must have a home in core.
INDICATOR_TABLES = {
    "attendance": "core.attendance",
    "assessments": "core.assessments",
    "assignment completion": "core.submissions",
    "learning activity": "core.activity",
}

EXPECTED_TABLES = {
    "core.teachers", "core.students", "core.subjects", "core.sections", "core.enrolments",
    "core.attendance", "core.assessments", "core.assignments", "core.submissions",
    "core.activity", "core.outcomes", "restricted.demographics",
}


@pytest.fixture(scope="module")
def conn():
    try:
        c = psycopg.connect(settings.conninfo(), connect_timeout=3)
    except psycopg.OperationalError as e:
        pytest.skip(f"database unavailable: {e}")
    yield c
    c.close()


def test_connect(conn):
    assert conn.execute("SELECT 1").fetchone() == (1,)


def test_create_and_drop_schema(conn):
    with conn.transaction(force_rollback=True):
        conn.execute("CREATE SCHEMA smoke_test")
        conn.execute("CREATE TABLE smoke_test.t (x int)")
        conn.execute("INSERT INTO smoke_test.t VALUES (1)")
        assert conn.execute("SELECT x FROM smoke_test.t").fetchone() == (1,)
        conn.execute("DROP SCHEMA smoke_test CASCADE")


def test_expected_tables_exist(conn):
    rows = conn.execute(
        "SELECT table_schema || '.' || table_name FROM information_schema.tables"
        " WHERE table_schema IN ('core', 'restricted')"
    ).fetchall()
    assert EXPECTED_TABLES <= {r[0] for r in rows}


@pytest.mark.parametrize("indicator,table", INDICATOR_TABLES.items())
def test_every_indicator_has_a_table(conn, indicator, table):
    schema, name = table.split(".")
    found = conn.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_schema = %s AND table_name = %s", [schema, name]
    ).fetchone()
    assert found, f"no table for indicator '{indicator}'"


def test_score_range_enforced(conn):
    """score must lie in [0, max_score] -- the DB rejects bad marks even if ETL misses them."""
    with conn.transaction(force_rollback=True):
        conn.execute("INSERT INTO core.teachers VALUES ('t1', 'T', 'teacher')")
        conn.execute("INSERT INTO core.students VALUES ('s1', '2026', 'BSc', 1)")
        conn.execute("INSERT INTO core.subjects VALUES ('sub1', 'Maths', 'Science', 0.5)")
        conn.execute("INSERT INTO core.terms VALUES ('smoke-term', DATE '2026-09-07', 16)")
        conn.execute("INSERT INTO core.sections VALUES ('sec1', 'sub1', 'smoke-term', 't1')")
        conn.execute("INSERT INTO core.enrolments VALUES ('s1', 'sec1')")
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute("INSERT INTO core.assessments VALUES ('s1', 'sec1', 'q1', 3, 'quiz', 12, 10)")
