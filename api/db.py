"""Connection pool and the per-request connection dependency."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import Request
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


def make_pool(conninfo: str) -> ConnectionPool:
    return ConnectionPool(conninfo, min_size=1, max_size=8, open=False, kwargs={"row_factory": dict_row})


def get_conn(request: Request) -> Iterator[Connection]:
    """One pooled connection per request; committed on success, rolled back on error."""
    with request.app.state.pool.connection() as conn:
        yield conn


def current_model_version(conn: Connection) -> str | None:
    row = conn.execute("SELECT model_version FROM ml.predictions ORDER BY created_at DESC LIMIT 1").fetchone()
    return row["model_version"] if row else None


def current_term(conn: Connection) -> str | None:
    row = conn.execute("SELECT term FROM core.terms ORDER BY start_date DESC LIMIT 1").fetchone()
    return row["term"] if row else None
