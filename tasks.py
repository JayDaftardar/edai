"""Project task runner. The Makefile delegates here so tasks also work without `make`.

Usage: python tasks.py <task> [extra args]   (tasks listed in TASKS below)
"""

from __future__ import annotations

import subprocess
import sys

import psycopg
from psycopg import sql

from config import API_ROLE, AUDIT_ROLE, ROOT, settings

SCHEMA_FILE = ROOT / "db" / "schema.sql"
MIGRATIONS_DIR = ROOT / "db" / "migrations"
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
        for role, password in [(API_ROLE, settings.db_api_password), (AUDIT_ROLE, settings.db_audit_password)]:
            if not password:
                print(f"role {role}: skipped (password not set in .env)")
                continue
            exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", [role]).fetchone()
            conn.execute(sql.SQL(("ALTER" if exists else "CREATE") + " ROLE {} LOGIN PASSWORD {}").format(
                sql.Identifier(role), sql.Literal(password)))
            conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(db, sql.Identifier(role)))
            print(f"role {role}: {'updated' if exists else 'created'} (grants are applied by db-migrate / db-reset)")


def db_reset(db_name: str | None = None) -> None:
    """Drop all LearnPulse schemas and re-apply db/schema.sql plus every migration."""
    ddl = SCHEMA_FILE.read_text(encoding="utf-8")
    with psycopg.connect(settings.conninfo(dbname=db_name)) as conn:
        for schema in APP_SCHEMAS:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
        conn.execute(ddl)
        _apply_migrations(conn)
        n = conn.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema = ANY(%s)", [APP_SCHEMAS]
        ).fetchone()[0]
    print(f"schema applied: {len(APP_SCHEMAS)} schemas, {n} tables")


def setup_terms() -> None:
    from ml.terms import setup_terms as _setup

    _setup()


def _apply_migrations(conn) -> list[str]:
    """Apply db/migrations/*.sql in name order. Each file must be idempotent (IF NOT EXISTS)."""
    names = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        conn.execute(path.read_text(encoding="utf-8"))
        names.append(path.name)
    return names


def db_migrate(db_name: str | None = None) -> None:
    """Bring an existing database up to date without dropping data."""
    with psycopg.connect(settings.conninfo(dbname=db_name)) as conn:
        names = _apply_migrations(conn)
    print(f"migrations applied: {names or 'none'}")


def run(*cmd: str) -> None:
    sys.exit(subprocess.call([sys.executable, "-m", *cmd], cwd=ROOT))


TASKS = {
    "db-init": lambda: db_init(),
    "db-reset": lambda: db_reset(),
    "db-migrate": lambda: db_migrate(),
    "generate": lambda *args: run("etl.generate_synthetic", *args),
    "load-synthetic": lambda *args: run("etl.load_synthetic", *args),
    "setup-terms": lambda: setup_terms(),
    "features": lambda *args: run("features.build_features", *args),
    "train": lambda *args: run("ml.train", *args),
    "predict": lambda *args: run("ml.predict", *args),
    "profiles": lambda *args: run("ml.cluster_profiles", *args),
    "fairness": lambda *args: run("ml.fairness", "run", *args),
    "mitigate": lambda *args: run("ml.mitigate", *args),
    "retention": lambda *args: run("ml.retention", *args),
    "effectiveness": lambda *args: run("ml.effectiveness", *args),
    "sequence": lambda *args: run("ml.sequence_compare", *args),
    "simulate-feedback": lambda *args: run("ml.simulate_feedback", *args),
    "tokens": lambda *args: run("api.auth", *args),
    "api": lambda *args: run("uvicorn", "api.main:app", "--port", "8010", *args),
    "dashboard": lambda *args: run("streamlit", "run", "dashboard/Home.py", *args),
    "lint": lambda *args: run("ruff", "check", ".", *args),
    "test": lambda *args: run("pytest", *args),
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        sys.exit(f"usage: python tasks.py <{' | '.join(TASKS)}> [extra args]")
    TASKS[sys.argv[1]](*sys.argv[2:])
