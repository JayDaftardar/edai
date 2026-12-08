"""Run read-only HTTP checks against the local LearnPulse synthetic demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def check(condition: bool, label: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {label}")
    print(f"PASS: {label}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=int, default=8010)
    parser.add_argument("--dashboard-port", type=int, default=8501)
    parser.add_argument("--term", default="2028-T1")
    parser.add_argument("--week", type=int, default=7)
    args = parser.parse_args()

    try:
        users = json.loads((ROOT / "data/demo_tokens.json").read_text(encoding="utf-8"))
        teacher = next(user for user in users if user["role"] == "teacher")
        advisor = next(user for user in users if user["role"] == "advisor")
        admin = next(user for user in users if user["role"] == "admin")
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        raise SystemExit("Run 'python tasks.py tokens demo' after creating and scoring the demo.") from exc

    def auth(user: dict) -> dict[str, str]:
        return {"Authorization": f"Bearer {user['token']}"}

    # Loopback only: demo credentials must not leave the local computer.
    with httpx.Client(base_url=f"http://127.0.0.1:{args.api_port}", timeout=30, trust_env=False) as api:
        health = api.get("/health")
        check(health.status_code == 200 and health.json()["database"], "API and database health")
        check(bool(health.json()["model_version"]), "API serves a trained model")
        check(api.get("/me").status_code == 401, "Unauthenticated identity request returns 401")
        who = api.get("/me", headers=auth(teacher))
        check(who.status_code == 200 and who.json()["role"] == "teacher", "Teacher sign-in")

        params = {"term": args.term, "week": args.week}
        mine = api.get("/sections", params=params, headers=auth(teacher)).raise_for_status().json()
        all_sections = api.get("/sections", params=params, headers=auth(advisor)).raise_for_status().json()
        check(bool(mine), "Teacher has visible sections")
        mine_ids = {section["section_id"] for section in mine}
        other = next((section["section_id"] for section in all_sections if section["section_id"] not in mine_ids), None)
        check(
            other is not None and api.get(f"/sections/{other}/students", headers=auth(teacher)).status_code == 403,
            "A different teacher's section returns 403",
        )

        section = max(mine, key=lambda item: item["n_high"] + item["n_medium"])["section_id"]
        rows = api.get(f"/sections/{section}/students", params={"week": args.week}, headers=auth(teacher))
        check(rows.status_code == 200 and bool(rows.json()["students"]), "Section has weekly predictions")
        student = next((row for row in rows.json()["students"] if row["top_reasons"]), None)
        check(student is not None, "At least one prediction has stored explanations")
        missing = api.get(f"/sections/{section}/students", params={"week": 52}, headers=auth(teacher))
        check(missing.status_code == 200 and not missing.json()["students"], "A week without scores returns no rows")
        check(api.get("/model/health", headers=auth(teacher)).status_code == 403, "Model health is admin-only")
        model = api.get("/model/health", headers=auth(admin))
        check(
            model.status_code == 200 and model.json()["explanations"] > 0,
            "Admin can see model health and explanation count",
        )

    with httpx.Client(timeout=15, trust_env=False) as frontend:
        response = frontend.get(f"http://127.0.0.1:{args.dashboard_port}/_stcore/health")
        check(response.status_code == 200 and response.text.strip() == "ok", "Streamlit server health")


if __name__ == "__main__":
    main()
