import psycopg
import pytest

from config import settings

TEST_DB = "learnpulse_test"


@pytest.fixture(scope="module")
def test_db():
    """A freshly reset `learnpulse_test` database (one per test module). Skips if Postgres is unavailable."""
    if not settings.pg_superuser_password:
        pytest.skip("PG_SUPERUSER_PASSWORD not set")
    import tasks

    try:
        tasks.db_init(TEST_DB)
    except psycopg.OperationalError as e:
        pytest.skip(f"database unavailable: {e}")
    tasks.db_reset(TEST_DB)
    return settings.conninfo(dbname=TEST_DB)
