"""LearnPulse API: the only way the dashboard (or any client) reads student data.

Run:  python tasks.py api        (http://localhost:8010/docs for interactive docs)
Auth: `Authorization: Bearer <token>`; get demo tokens with `python tasks.py tokens demo`.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.db import make_pool
from api.routers import actions, enhancements, governance, sections, students, subjects, system
from config import settings

DESCRIPTION = """
Student Learning Risk & Intervention Intelligence: support priorities, reasons and trends for teachers.

* **Support priority** (High / Medium / Low) is a prompt for a check-in, never a label or a grade.
* Teachers see only the sections they teach; advisors and admins see all sections.
* Every student-level read is recorded in `audit.access_log`.
* Students are identified by pseudonymous keys only.
"""


def create_app(conninfo: str | None = None) -> FastAPI:
    pool = make_pool(conninfo or settings.api_conninfo())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool.open(wait=True, timeout=10)
        yield
        pool.close()

    app = FastAPI(title="LearnPulse API", version="0.10.0", description=DESCRIPTION, lifespan=lifespan)
    app.state.pool = pool
    for r in (system.router, sections.router, students.router, actions.router, subjects.router,
              governance.router, enhancements.router):
        app.include_router(r)
    return app


app = create_app()
