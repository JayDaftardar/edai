# LearnPulse API

FastAPI service over predictions, explanations and features. The dashboard (Phase 7) and any other
client read student data only through this API, never straight from the database.

```bash
python tasks.py db-migrate        # once: adds core.api_tokens and audit.access_log to an existing DB
python tasks.py tokens demo       # tokens for one teacher, one advisor, one admin -> data/demo_tokens.json
python tasks.py api               # http://localhost:8010/docs (interactive; click "Authorize")
```

```bash
curl -H "Authorization: Bearer <token>" "localhost:8010/sections/MATH101-2029-T1-01/students?week=7"
```

## Access

| Role | Sees |
|---|---|
| teacher | the sections they teach, and their students' data in those sections only |
| advisor | every section (student-support staff) |
| admin | everything, plus `/model/health` |

- **Tokens:** `Authorization: Bearer <token>`. Only the SHA-256 hash is stored, in `core.api_tokens`. Issue more with `python -m api.auth issue --user T004`; revoke with `python -m api.auth revoke --user T004`.
- **Errors:** a missing, invalid or revoked token gets **401**. Another teacher's section gets **403**. A student who isn't in the caller's sections gets **404**, so student keys can't be probed for existence.
- **Audit:** every student-level read (priority list, timeline, explanation) adds a row to `audit.access_log` with who, when, path, section, student and status.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and current model version (no auth) |
| GET | `/me` | The authenticated user |
| GET | `/sections?term=&week=` | The caller's sections with High/Medium counts. Default: newest term, latest week |
| GET | `/sections/{id}/students?week=` | Priority list, sorted by probability. Each row has priority, change since last week, top 2 reasons, projected mark range and key indicators |
| GET | `/students/{key}/timeline?subject=` | Weekly indicators and predictions per visible section, with section medians for comparison |
| GET | `/students/{key}/explain?subject=&week=` | "Why flagged" (up to 3) and "what's going well" (up to 2), with SHAP contributions |
| GET | `/subjects/{id}/trends?term=` | Cohort quartiles per week, late share, share flagged, and a hard-week alert (aggregates only; teachers need to teach the subject) |
| GET | `/terms` | Terms, newest first, with the latest week that has predictions |
| GET | `/students/{key}/recommendations?subject=&week=` | Profile and up to 3 suggested actions, each with a "because" (none at Low priority) |
| GET | `/students/{key}/history?subject=` | Feedback given and actions logged |
| POST | `/feedback` | `{student_key, section_id, week?, verdict, note?}`; verdict is `agree`, `disagree`, `already_aware` or `not_relevant` |
| POST | `/interventions` | `{student_key, section_id, action, action_date?, week?, note?}`; action is a playbook id or `other` |
| GET | `/model/health` | Model version, held-out test metrics, prediction and explanation counts, feedback agreement (admin) |
| GET | `/model/feedback?term=` | Agreement by week and the latest "Disagree" cases (admin) |
| GET | `/effectiveness?term=&profile=` | How outcomes compared for students who received each action and matched similar students (final mark, Fail or Withdraw, risk change), with intervals. Always `evidence_quality: "low"` plus a caveat and a how-to-read note |
| GET | `/students/{key}/study-suggestions?subject=&week=` | Weak quiz topics (relative to the student's own other topics and the class) with catalogued resources, using quizzes up to `week` |
| GET | `/fairness/latest?term=&scenario=` | Newest fairness run per model version, term and scenario: per-group metrics, alerts and proxy audit (admin) |
| GET | `/audit/access?days=&user_id=&student_key=&limit=` | Who read which student data, with a per-person summary and reads per day (admin) |

`week` replays the term, which is useful for demos: `?week=5` shows exactly what was known at the end of week 5.

Priority-list rows also carry `profile`, `review_status` (latest feedback up to that week), `last_review_week`
and `actions_logged`. Writes follow the same scoping: teachers can only give feedback and log actions in
their own sections. See [interventions.md](interventions.md). Fairness monitoring and the access log are in
[fairness.md](fairness.md) and [responsible_use.md](responsible_use.md).

## Database role

The API connects as `learnpulse_api` (set `DB_API_PASSWORD`; `python tasks.py db-init` creates the role and
`db-migrate` grants it access). That role reads core, features, ml and audit data and may only *insert* feedback,
actions and access-log rows. It has **no access** to `restricted.*` (demographics, ID map), `raw.*`, the synthetic
answer key, and it cannot write predictions or change tokens. If `DB_API_PASSWORD` is blank the API falls back to
the owner role, which is fine on a laptop but not for a deployment.

## Wording

Responses use **support priority** (High / Medium / Low) and **probability**. The probability is described in
the schema as a calibrated prompt for a check-in, not a judgement. The OpenAPI spec never contains
"at-risk" or any demographic field; `tests/test_api.py` checks this.

## Implementation

- **Code layout:** `api/main.py` (app factory with a psycopg connection pool), `api/auth.py` (tokens, roles, scoping, access log and token CLI), `api/schemas.py` (Pydantic response models) and `api/routers/` (system, sections, students, subjects).
- **Model version served:** the most recently written one in `ml.predictions`.
- **Tests:** `tests/test_api.py` seeds a test database (one term, a quick model, predictions, tokens) and checks every endpoint against direct SQL, plus every scoping and auth rule.
