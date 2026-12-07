"""Project configuration, read from environment variables / `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
API_ROLE, AUDIT_ROLE = "learnpulse_api", "learnpulse_audit"
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    db_host: str = os.getenv("DB_HOST", "localhost")
    db_port: int = int(os.getenv("DB_PORT", "5432"))
    db_name: str = os.getenv("DB_NAME", "learnpulse")
    db_user: str = os.getenv("DB_USER", "learnpulse_app")
    db_password: str = os.getenv("DB_PASSWORD", "")
    # Superuser credentials are only needed by `make db-init`.
    pg_superuser: str = os.getenv("PG_SUPERUSER", "postgres")
    pg_superuser_password: str = os.getenv("PG_SUPERUSER_PASSWORD", "")
    # Least-privilege roles (Phase 9): the API/dashboard role cannot read the `restricted` schema; the
    # fairness-audit role can read demographics but nothing sensitive beyond that. Blank = fall back to the
    # app role (fine on a laptop, not for a deployment).
    db_api_password: str = os.getenv("DB_API_PASSWORD", "")
    db_audit_password: str = os.getenv("DB_AUDIT_PASSWORD", "")
    # Secret salt for student pseudonymisation. Changing it changes every student_key.
    pseudonym_salt: str = os.getenv("PSEUDONYM_SALT", "")
    # Institution's UTC offset: week cutoffs are local midnight at the start of each Monday.
    institution_utc_offset: str = os.getenv("INSTITUTION_UTC_OFFSET", "+05:30")

    def conninfo(self, superuser: bool = False, dbname: str | None = None) -> str:
        """libpq connection string for psycopg."""
        user = self.pg_superuser if superuser else self.db_user
        password = self.pg_superuser_password if superuser else self.db_password
        return (
            f"host={self.db_host} port={self.db_port} dbname={dbname or self.db_name} "
            f"user={user} password={password}"
        )

    def _role_conninfo(self, role: str, password: str, dbname: str | None) -> str:
        return (f"host={self.db_host} port={self.db_port} dbname={dbname or self.db_name} "
                f"user={role} password={password}")

    def api_conninfo(self, dbname: str | None = None) -> str:
        """Connection for the serving API: no access to demographics or the ID map."""
        if not self.db_api_password:
            return self.conninfo(dbname=dbname)
        return self._role_conninfo(API_ROLE, self.db_api_password, dbname)

    def audit_conninfo(self, dbname: str | None = None) -> str:
        """Connection for fairness audits: may read restricted.demographics."""
        if not self.db_audit_password:
            return self.conninfo(dbname=dbname)
        return self._role_conninfo(AUDIT_ROLE, self.db_audit_password, dbname)

    @property
    def sqlalchemy_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )


settings = Settings()
