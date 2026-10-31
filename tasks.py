"""Project task runner. The Makefile delegates here so tasks also work without `make`.

Usage: python tasks.py <task> [extra args]   (tasks listed in TASKS below)
"""

from __future__ import annotations

import subprocess
import sys

import psycopg
from psycopg import sql

from config import ROOT, settings

SCHEMA_FILE = ROOT / "db" / "schema.sql"
APP_SCHEMAS = ["raw", "core", "features", "ml", "audit", "restricted"]


def db_init(db_name: str | None = None) -> None:
    """Create the app role and the learnpulse database (idempotent). Needs superuser."""
    db_name = db_name or settings.db_name
    if not settings.pg_superuser_password:
        sys.exit("PG_SUPERUSER_PASSWORD is not set (see .env.example)")
    if not settings.db_password:
        sys.exit("DB_PASSWORD is not set (see .env.example)")

    with psycopg.connect(settings.conninfo(superuser=True, dbname="postgres"), autocommit=True) as conn:
        role = sql.Identifier(settings.db_user)
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", [settings.db_user]).fetchone()
        verb = "ALTER" if exists else "CREATE"
        conn.execute(
            sql.SQL(verb + " ROLE {} LOGIN PASSWORD {}").format(role, sql.Literal(settings.db_password))
        )
        print(f"role {settings.db_user}: {'updated' if exists else 'created'}")

        if conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", [db_name]).fetchone():
            print(f"database {db_name}: already exists")
        else:
            conn.execute(
                sql.SQL("CREATE DATABASE {} OWNER {} ENCODING 'UTF8' TEMPLATE template0").format(
                    sql.Identifier(db_name), role
                )
            )
            print(f"database {db_name}: created")

    # The app role owns everything it creates; nobody else gets default access.
    with psycopg.connect(settings.conninfo(superuser=True, dbname=db_name), autocommit=True) as conn:
        db = sql.Identifier(db_name)
        conn.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(db))
        conn.execute("REVOKE ALL ON SCHEMA public FROM PUBLIC")


def db_reset(db_name: str | None = None) -> None:
    """Drop all LearnPulse schemas and re-apply db/schema.sql."""
    ddl = SCHEMA_FILE.read_text(encoding="utf-8")
    with psycopg.connect(settings.conninfo(dbname=db_name)) as conn:
        for schema in APP_SCHEMAS:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
        conn.execute(ddl)
        n = conn.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema = ANY(%s)", [APP_SCHEMAS]
        ).fetchone()[0]
    print(f"schema applied: {len(APP_SCHEMAS)} schemas, {n} tables")


def setup_terms() -> None:
    from ml.terms import setup_terms as _setup

    _setup()


def run(*cmd: str) -> None:
    sys.exit(subprocess.call([sys.executable, "-m", *cmd], cwd=ROOT))


TASKS = {
    "db-init": lambda: db_init(),
    "db-reset": lambda: db_reset(),
    "generate": lambda *args: run("etl.generate_synthetic", *args),
    "load-synthetic": lambda *args: run("etl.load_synthetic", *args),
    "setup-terms": lambda: setup_terms(),
    "features": lambda *args: run("features.build_features", *args),
    "train": lambda *args: run("ml.train", *args),
    "predict": lambda *args: run("ml.predict", *args),
    "lint": lambda *args: run("ruff", "check", ".", *args),
    "test": lambda *args: run("pytest", *args),
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        sys.exit(f"usage: python tasks.py <{' | '.join(TASKS)}> [extra args]")
    TASKS[sys.argv[1]](*sys.argv[2:])
