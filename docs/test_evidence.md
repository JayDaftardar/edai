# LearnPulse fresh-run test evidence

**Run date:** 8 December 2026. **Platform:** clean Linux checkout, Python 3.12.16, PostgreSQL 16.2, pinned `requirements.txt`. **Source revision:** `d856ee8` plus the Python version-metadata correction, local dashboard proxy fix, test-fixture corrections and smoke script in this delivery. The database was created for this run and used only synthetic records.

The complete seven-term run was scored, audited and used for the live checks.

## Observed outcomes

| Check | Expected | Observed |
| --- | --- | --- |
| Dependency install and lint | The pinned dependencies install and lint passes. | Passed. |
| Fresh PostgreSQL setup | Create the demo database, schema and least-privilege roles. | Passed. |
| Ingestion and features | Load the configured terms and build time-aware snapshots. | Passed: 7 synthetic terms, 755,520 weekly feature rows. |
| Train and evaluate | Save classifier, baseline and regressor. Evaluate on the held-out term. | Passed on 2028-T1: PR-AUC 0.827 against 0.812 for logistic regression, Brier score 0.087, ECE 0.006. |
| Score and audit | Persist forecasts, explanations and fairness runs. | Passed: 755,520 predictions, 2,698,109 explanations and 2,205 fairness-metric rows across seven audited terms. |
| Automated suite | ETL, leakage, models, authorization, dashboard and fairness tests pass. | 147 passed in the full suite before the live proxy fix; 22 targeted dashboard and DB checks passed after it; no failures. |
| Live HTTP smoke | Running API and UI respond. Valid and invalid requests return expected results. | 12/12 checks passed. |
| Headless dashboard flow | A teacher signs in and opens a populated student detail view against the live API. | 2/2 checks passed. |

The test suite emitted an upstream OpenTelemetry deprecation warning. The shifted robustness term contained 27.4% Fail/Withdraw outcomes, outside the generator's 20–25% standard target. The term loaded successfully and is used to test shift, not treated as a baseline cohort. No real faculty usability sessions or validation on real students were performed.

## Reproducibility and regression fixes

- The pinned NumPy, SHAP and XGBoost versions require Python 3.12 or newer. Package metadata and setup instructions now agree; the installed environment passed the dependency compatibility check.
- The live sign-in first failed under a machine-wide SOCKS proxy. The dashboard now bypasses ambient proxies only for loopback API URLs, while preserving proxy support for remote APIs. The new tests cover localhost, IPv4, IPv6 and a remote URL.
- The dashboard outage test now raises a connection error at the HTTP transport layer. It previously overrode `get()`, while the client called `request()`, so the test could hit a network path instead of reliably simulating an outage.
- The database score-range smoke test seeds an independent term before inserting its section. That satisfies the foreign key in an empty database and ensures the test reaches the score-range constraint it intends to verify.

## Live checks

- API and database health.
- API serves a trained model.
- Unauthenticated identity request returns 401.
- Teacher sign-in.
- Teacher has visible sections.
- A different teacher's section returns 403.
- Section has weekly predictions.
- At least one prediction has stored explanations.
- A week without scores returns no rows.
- Model health is admin-only.
- Admin can see model health and explanation count.
- Streamlit server health.
- teacher signs in through Streamlit and sees a populated priority list.
- student detail renders support priority and a plot against the live FastAPI server.

## Reproduce

1. Use the [local setup](../README.md) from a clean clone and a disposable PostgreSQL instance. Start both web services after model scoring and demo-token creation.
2. Run `python tasks.py lint` and `python tasks.py test -ra`. Integration tests need the local PostgreSQL instance and initialized demo database. Verify that they execute rather than pass by being skipped.
3. With the API and dashboard running, run `python scripts/smoke_demo.py`. It sends only GET requests to local services and never prints demo credentials. The API records its normal access audit events.
4. Use the [live demo runbook](final_demo.md) for a manual rehearsal. Only write feedback or log actions in the disposable synthetic database.

Training rewrites local evaluation figures and a report in `docs/`; this delivery leaves the original v2 evaluation artifacts unchanged on GitHub. The values above come from the separate fresh run.
