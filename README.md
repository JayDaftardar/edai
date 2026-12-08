# LearnPulse

LearnPulse helps faculty identify students who may benefit from an early check-in. It combines attendance, assessment performance, assignment submissions and learning activity into weekly support priorities and explains which indicators contributed. A flag is a prompt for human review, not a student label, a diagnosis or a reason to penalise anyone.

## Architecture

```text
Synthetic college records → ETL validation → PostgreSQL → weekly features
  → risk prediction and explanations → FastAPI → Streamlit faculty dashboard
```

The dashboard calls the API rather than connecting directly to the database. Access is scoped by role, and student-level reads are audited. The local demo uses synthetic data only; it does not require a paid service.

## Run locally

Use Python 3.12 or newer and a **dedicated local PostgreSQL instance** for the demo. The commands below run from the repository root and do not require Make.

1. Create and activate a virtual environment (`python -m venv .venv`; on Windows PowerShell, `.\.venv\Scripts\Activate.ps1`; on macOS/Linux, `source .venv/bin/activate`). Run `python -m pip install -r requirements.txt`.
2. Copy [`.env.example`](.env.example) to `.env`. For this demo, point the connection at a dedicated local PostgreSQL instance. Set your local PostgreSQL administrator credentials, the application and service-role passwords, and a stable pseudonymisation salt. Do not commit `.env` or demo tokens.
3. On a **new, disposable demo database only**, run:

   ```sh
   python tasks.py db-init
   python tasks.py db-reset
   python tasks.py setup-terms
   python tasks.py train --version local-demo
   python tasks.py predict --version local-demo
   python tasks.py tokens demo
   ```

   `db-reset` drops the LearnPulse schemas and their data. Do not run it against an existing database whose contents you need. The term setup generates and loads seven synthetic terms and builds weekly features. Training and scoring all terms can take several minutes. If term loading finishes but feature building is interrupted, run `python tasks.py features` before training.

4. Start `python tasks.py api` and `python tasks.py dashboard --server.address 127.0.0.1` in separate terminals using the same environment. Open [the dashboard](http://localhost:8501) and use a teacher token from the locally generated `data/demo_tokens.json`. [API docs](http://localhost:8010/docs) are available while the API is running.
5. Follow the [demo walkthrough](docs/dashboard.md) and [worked example](docs/mvp_demo.md) to review how a support priority and its explanations evolve through the term.

## Tests and evidence

With the API and dashboard running, use `python scripts/smoke_demo.py` to verify the local service, sign-in, section scoping and prediction output.

Run `python tasks.py test -m "not db"` for the non-database checks and `python tasks.py lint` for linting. Tests marked `db` require the local PostgreSQL setup.

- [Final project report](docs/final_report.md), [live demo runbook](docs/final_demo.md) and [fresh-run test evidence](docs/test_evidence.md)
- [Data dictionary](docs/data_dictionary.md) and [project brief](project.md)
- [Model card](docs/model_card.md), [held-out evaluation](docs/model_evaluation.md) and [explanation evaluation](docs/explainability.md)
- [API contract](docs/api.md), [fairness findings](docs/fairness.md) and [responsible-use policy](docs/responsible_use.md)

Results on simulated terms are not evidence that the model will work on a real cohort. Review explanations in context and use the system only to inform support decisions.

## Submission evidence

| Area | Evidence or remaining work |
| --- | --- |
| Problem, requirements and scope | The [brief](project.md) defines the MVP. The [final report](docs/final_report.md) covers scope, requirements and acceptance criteria. |
| Architecture and data | See the [report diagram](docs/final_report.md#architecture-and-requirements), [data dictionary](docs/data_dictionary.md) and [synthetic data analysis](docs/synthetic_data.md). |
| Model and API | See the [model card](docs/model_card.md), [held-out synthetic evaluation](docs/model_evaluation.md) and [API contract](docs/api.md). |
| Reliability and demo | See [observed test results](docs/test_evidence.md) and the [live demonstration sequence](docs/final_demo.md). |
| Governance | See [responsible use](docs/responsible_use.md) and [fairness evidence and limits](docs/fairness.md). |
| Final handoff | Rehearse the demo with the team and use the [execution plan](plan.md) to track remaining delivery tasks. |
