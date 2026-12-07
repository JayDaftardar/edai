"""Bearer-token auth, role scoping and access logging.

Roles
    teacher  sees only the sections they teach (and those students' data in those sections)
    advisor  sees every section (student-support staff)
    admin    sees everything, including model health

Tokens are random strings; only their SHA-256 hash is stored in core.api_tokens.

Usage:
    python -m api.auth demo                       # tokens for one teacher, one advisor, one admin
    python -m api.auth issue --user T001 --label "laptop"
    python -m api.auth revoke --user T001
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
from dataclasses import dataclass

import psycopg
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg import Connection

from api.db import get_conn
from config import ROOT, settings

bearer = HTTPBearer(auto_error=False, description="API token from `python -m api.auth demo`")
DEMO_TOKENS_FILE = ROOT / "data" / "demo_tokens.json"


@dataclass(frozen=True)
class User:
    user_id: str
    name: str
    role: str

    @property
    def sees_all_sections(self) -> bool:
        return self.role in ("advisor", "admin")


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(bearer),
                 conn: Connection = Depends(get_conn)) -> User:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token",
                            headers={"WWW-Authenticate": "Bearer"})
    row = conn.execute("""
        SELECT t.teacher_id, t.name, t.role FROM core.api_tokens k JOIN core.teachers t USING (teacher_id)
        WHERE k.token_hash = %s AND k.revoked_at IS NULL""", [hash_token(creds.credentials)]).fetchone()
    if row is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or revoked token",
                            headers={"WWW-Authenticate": "Bearer"})
    return User(row["teacher_id"], row["name"], row["role"])


def require_role(*roles: str):
    def dep(user: User = Depends(current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Requires role: {', '.join(roles)}")
        return user
    return dep


def section_scope(user: User) -> tuple[str, dict]:
    """SQL condition (on alias `s` = core.sections) limiting rows to sections the user may see."""
    if user.sees_all_sections:
        return "TRUE", {}
    return "s.teacher_id = %(scope_user)s", {"scope_user": user.user_id}


def check_section(conn: Connection, user: User, section_id: str) -> dict:
    """The section row, or 404 if it doesn't exist / 403 if it isn't the user's."""
    row = conn.execute("""
        SELECT s.section_id, s.subject_id, sub.name AS subject_name, s.term, s.teacher_id
        FROM core.sections s JOIN core.subjects sub USING (subject_id) WHERE s.section_id = %s""",
                       [section_id]).fetchone()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Section not found")
    if not user.sees_all_sections and row["teacher_id"] != user.user_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Not your section")
    return row


def log_access(conn: Connection, user: User, request: Request, *, section_id: str | None = None,
               student_key: str | None = None, n_students: int | None = None, code: int = 200) -> None:
    conn.execute("""
        INSERT INTO audit.access_log (user_id, role, method, path, section_id, student_key, n_students, status)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                 [user.user_id, user.role, request.method, request.url.path, section_id, student_key, n_students,
                  code])


# ---------------------------------------------------------------------------
# Token CLI
# ---------------------------------------------------------------------------


def issue(conn, user_id: str, label: str | None = None) -> str:
    token = secrets.token_urlsafe(32)
    conn.execute("INSERT INTO core.api_tokens (token_hash, teacher_id, label) VALUES (%s, %s, %s)",
                 [hash_token(token), user_id, label])
    return token


def demo_users(conn) -> list[tuple[str, str, str]]:
    """First teacher with sections in the newest term, first advisor, first admin."""
    teacher = conn.execute("""
        SELECT t.teacher_id, t.name, t.role FROM core.teachers t JOIN core.sections s USING (teacher_id)
        WHERE s.term = (SELECT term FROM core.terms ORDER BY start_date DESC LIMIT 1)
        ORDER BY t.teacher_id LIMIT 1""").fetchone()
    others = conn.execute("""
        SELECT DISTINCT ON (role) teacher_id, name, role FROM core.teachers
        WHERE role IN ('advisor', 'admin') ORDER BY role, teacher_id""").fetchall()
    return [u for u in [teacher, *others] if u]


def brief_example_teacher(conn) -> tuple[str, str, str, int] | None:
    """Teacher of the MVP demo student (ml/demo.py) in the test term, to open the demo at week 7."""
    try:
        from ml.demo import pick
        from ml.predict import latest_version
        from ml.terms import load_terms

        term = load_terms()["test"]["term"]
        key = pick(conn, term, latest_version())
    except Exception:  # no model or predictions yet
        return None
    if key is None:
        return None
    row = conn.execute("SELECT t.teacher_id, t.name FROM core.sections s JOIN core.teachers t USING (teacher_id)"
                       " WHERE s.section_id = %s", [key[1]]).fetchone()
    return (row[0], row[1], term, 7)


def enhancements_example(conn) -> dict | None:
    """A student in the enhancements term (ml/terms.yaml) who was acted on, is flagged High at week 12 and has
    weak quiz topics: opens the demo of the trajectory, comparison and study-suggestion panels."""
    try:
        from ml.predict import latest_version
        from ml.terms import load_terms

        term = load_terms()["enhancements"]["term"]
        rows = conn.execute("""
            SELECT i.student_key, s.subject_id, s.section_id, s.teacher_id, t.name
            FROM ml.interventions i JOIN core.sections s USING (section_id)
            JOIN core.teachers t ON t.teacher_id = s.teacher_id
            JOIN ml.predictions p ON p.student_key = i.student_key AND p.section_id = i.section_id AND p.week = 12
                 AND p.model_version = %s
            JOIN ml.profiles pr ON pr.prediction_id = p.prediction_id
            WHERE s.term = %s AND i.simulated AND p.band = 'High'
              AND pr.profile IN ('Content struggle', 'Time management')   -- profiles with enough comparison pairs
            ORDER BY i.week, i.student_key LIMIT 40""", [latest_version(), term]).fetchall()
        from ml import study

        for key, subject, section, teacher, name in rows:
            quiz = conn.execute("""
                SELECT a.student_key, tp.topic, (a.score / a.max_score)::float8 AS pct FROM core.assessments a
                JOIN core.assessment_topics tp ON tp.subject_id = %s AND tp.assessment_id = a.assessment_id
                WHERE a.section_id = %s AND a.type = 'quiz' AND a.score IS NOT NULL AND a.week <= 12""",
                                [subject, section]).fetchall()
            import pandas as pd

            df = pd.DataFrame(quiz, columns=["student_key", "topic", "pct"])
            if len(study.weak_topics(study.topic_table(df, key))) == 2:
                return {"user_id": teacher, "name": name, "term": term, "week": 12, "student_key": key,
                        "subject_id": subject}
    except Exception:  # term, model or predictions not set up yet
        return None
    return None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    p = sub.add_parser("issue")
    p.add_argument("--user", required=True)
    p.add_argument("--label")
    p = sub.add_parser("revoke")
    p.add_argument("--user", required=True)
    a = ap.parse_args(argv)

    with psycopg.connect(settings.conninfo()) as conn:
        if a.cmd == "issue":
            print(issue(conn, a.user, a.label))
        elif a.cmd == "revoke":
            n = conn.execute("UPDATE core.api_tokens SET revoked_at = now() WHERE teacher_id = %s"
                             " AND revoked_at IS NULL", [a.user]).rowcount
            print(f"revoked {n} token(s) for {a.user}")
        else:
            tokens = [{"user_id": uid, "name": name, "role": role, "token": issue(conn, uid, "demo")}
                      for uid, name, role in demo_users(conn)]
            brief = brief_example_teacher(conn)
            if brief:
                uid, name, term, week = brief
                tokens.insert(0, {"user_id": uid, "name": name, "role": "teacher", "term": term, "week": week,
                                  "label": "Teacher of the brief's example student",
                                  "token": issue(conn, uid, "demo-brief")})
            enh = enhancements_example(conn)
            if enh:
                tokens.insert(1, {**enh, "role": "teacher", "token": issue(conn, enh["user_id"], "demo-enhancements"),
                                  "label": "Teacher in the enhancements term (actions, topics)"})
            DEMO_TOKENS_FILE.parent.mkdir(parents=True, exist_ok=True)
            DEMO_TOKENS_FILE.write_text(json.dumps(tokens, indent=2) + "\n")
            for t in tokens:
                print(f"{t['role']:<8} {t['user_id']:<6} {t['name']:<20} {t.get('label', '')}")
            print(f"saved to {DEMO_TOKENS_FILE} (git-ignored)")


if __name__ == "__main__":
    main()
