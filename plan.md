# LearnPulse — Execution Plan

Student Learning Risk & Intervention Intelligence.
Goal: help teachers spot students who may need academic support early, explain why, and suggest actions — without labelling or penalising students.

We execute **one phase at a time**. Each phase ends with a working, demoable result and an exit checklist that must pass before the next phase starts.

---

## Overview

| Phase | Name | Main output | Brief features covered |
|---|---|---|---|
| 0 | Setup & foundations | Repo, environment, local Postgres, schema | — |
| 1 | Synthetic data generator | Reproducible synthetic college dataset + answer key | Data |
| 2 | Data integration (ETL) | Validated synthetic data loaded into Postgres | Student data integration |
| 3 | Feature pipeline | Weekly student×subject feature snapshots | (enables all ML) |
| 4 | Risk prediction | Calibrated classifier + score regressor, weekly predictions | Risk prediction |
| 5 | Explainability | SHAP values + plain-language reasons | Explainable factors |
| **—** | **MVP checkpoint** | Risk from ≥4 indicators with explanations | **MVP from brief** |
| 6 | API layer | FastAPI service over predictions/explanations | (backbone for UI) |
| 7 | Faculty dashboard | Streamlit: priority list, student detail, subject trends | Progress dashboard, Subject-level trends |
| 8 | Interventions & feedback | Risk profiles, playbook, feedback loop | Intervention recommendation, Faculty feedback |
| 9 | Bias monitoring & responsible use | Fairness audits, access roles, audit log, model card | Bias monitoring |
| 10 | Enhancements | Time-series progress, intervention effectiveness, personalised recommendations | Enhancements |
| 11 | Hardening & delivery | Tests, docs, demo script, report | — |

---

## Tech stack

- **Language:** Python 3.12 or newer
- **Data:** PostgreSQL 16 (native Windows install), SQL, Pandas, SQLAlchemy
- **ML:** scikit-learn, XGBoost, SHAP, Fairlearn
- **API:** FastAPI + Pydantic + Uvicorn
- **Dashboard:** Streamlit + Plotly
- **Tooling:** pytest, ruff, Makefile; joblib for model artifacts (MLflow optional)
- **Data source:** synthetic data only, produced by our own generator (no external datasets)

## Target repository layout

```
learnpulse/
├─ Makefile
├─ pyproject.toml / requirements.txt
├─ .env.example
├─ db/
│   ├─ schema.sql
│   └─ migrations/
├─ data/
│   └─ synthetic/      # generated CSVs (git-ignored)
├─ etl/
│   ├─ generate_synthetic.py
│   ├─ load_synthetic.py
│   └─ validate.py
├─ features/
│   ├─ build_weekly.sql
│   └─ build_features.py
├─ ml/
│   ├─ train_classifier.py
│   ├─ train_regressor.py
│   ├─ predict.py
│   ├─ explain.py
│   ├─ reasons.yaml          # SHAP → plain-language templates
│   ├─ cluster_profiles.py
│   ├─ playbook.yaml         # intervention rules
│   ├─ fairness.py
│   └─ artifacts/            # saved models (git-ignored)
├─ api/
│   ├─ main.py
│   ├─ routers/
│   ├─ schemas.py
│   └─ auth.py
├─ dashboard/
│   ├─ Home.py
│   └─ pages/
│       ├─ 1_My_Sections.py
│       ├─ 2_Student_Detail.py
│       ├─ 3_Subject_Trends.py
│       └─ 4_Bias_And_Model_Health.py
├─ notebooks/          # EDA only, never production logic
├─ tests/
└─ docs/
    ├─ model_card.md
    ├─ data_dictionary.md
    └─ responsible_use.md
```

---

## Phase 0 — Setup & foundations

**Goal:** a clean, reproducible project skeleton with a local Postgres database set up by one command.

**Tasks**
- [x] Initialise git repo, `.gitignore` (data/, artifacts/, .env)
- [x] Python environment + `requirements.txt` with pinned versions
- [x] Install PostgreSQL 16 natively (EDB Windows installer); create `learnpulse` database and app user
- [x] `.env.example` for DB credentials; config loader (`config.py`)
- [x] `db/schema.sql` with schemas `raw`, `core`, `features`, `ml`, `audit`
- [x] Core tables:
  - `core.students(student_key, cohort, programme, year)`
  - `core.subjects(subject_id, name, department, difficulty)`
  - `core.sections(section_id, subject_id, term, teacher_id)`
  - `core.enrolments(student_key, section_id)`
  - `core.attendance(student_key, section_id, class_date, present)`
  - `core.assessments(student_key, section_id, assessment_id, week, type, score, max_score)`
  - `core.assignments(assignment_id, section_id, due_at, weight)`
  - `core.submissions(student_key, assignment_id, submitted_at, grade, status)`
  - `core.activity(student_key, section_id, activity_date, clicks, minutes)`
  - `core.outcomes(student_key, section_id, final_mark, result)`
  - `restricted.demographics(student_key, gender, age_band, disability, deprivation_band, commuter)` — separate schema, restricted grants
  - `core.teachers(teacher_id, name, role)`
- [x] Makefile targets: `make db-init` (create DB + user), `make db-reset` (drop + reapply schema), `make lint`, `make test`
- [x] Smoke test: connect, create schema, drop schema

**Deliverables:** running local Postgres, applied schema, `docs/data_dictionary.md` (first draft).

**Exit criteria**
- `make db-init && make db-reset` works on a machine with Postgres 16 installed
- Schema review done: every brief indicator (attendance, assessments, assignments, activity) has a table

---

## Phase 1 — Synthetic data generator

**Goal:** a realistic, reproducible synthetic college where the true causes of risk are known.

**Design summary** (detailed in conversation / `docs/synthetic_data.md`)
- 16-week term, ~12 subjects across 4 departments, ~1,500 students taking 4–5 subjects each
- Hidden traits per student: `ability`, `engagement`, `organisation`, `subject_affinity[s]`, optional `shock(week, severity)`
- Archetypes: steady (~55%), high performer (~15%), content struggle (~10%), time management (~8%), gradual disengagement (~7%), sudden shock (~5%)
- Weekly dynamic engagement: `eng(i,t) = engagement − decline·t − shock·[t ≥ shock_week] + noise`
- Indicators generated from latent state:
  - Attendance: Bernoulli, `sigmoid(1.8 + 1.2·eng + slot effect)`
  - Activity: Negative Binomial clicks, `mean = exp(3.5 + 0.6·eng + 0.2·ability)`
  - Scores: `100·sigmoid(0.4 + 0.9·skill + noise)` with `skill = ability + affinity + 0.3·eng − difficulty − hard_week_bump`
  - Submissions: missing probability + days-late model driven by `organisation`, `eng`, and drift
- Outcome: weighted final mark → Pass / Distinction / Fail; Withdrawn if engagement collapses for 3+ weeks. Target fail+withdraw ≈ 20–25%
- Subject "hard weeks" (cohort-wide difficulty spikes) for subject-trend testing
- Demographics with realistic proportions; `--bias off|on` flag (on = commuters get an attendance penalty only, not ability)
- Data mess injection: ~3% missing attendance, duplicates, mixed date formats, one section with missing quiz marks
- `synthetic_truth` answer key: archetype, onset week, primary cause per student×subject

**Tasks**
- [x] `etl/generate_synthetic.py` with CLI flags: `--students`, `--seed`, `--bias`, `--archetype-mix`, `--shock-rate`, `--mess`
- [x] Write CSVs to `data/synthetic/<run_id>/`
- [x] Realism report notebook: distributions of each indicator, key correlations, outcome mix vs the target bands set in the design
- [x] Difficulty sanity check: a naive model on week-16 averages must **not** exceed ~0.95 AUC (else add noise)
- [x] Unit tests: same seed → identical output; archetype shares within tolerance; fail rate in target band

**Deliverables:** generator script, sample dataset (seed 42), `docs/synthetic_data.md`, realism report.

**Exit criteria**
- Reproducible output from a fixed seed
- Example scenario from the brief (good attendance, falling quizzes, repeated late submissions) visibly present in the data
- Realism checks pass (attendance↔final mark correlation ≈ 0.4–0.5; outcome mix in target band)

---

## Phase 2 — Student data integration (ETL)

**Goal:** load synthetic CSVs (and, later, a real institution's CSV export) into the same clean core schema.

**Tasks**
- [x] `etl/load_synthetic.py`: CSV → `raw.*` → clean → `core.*`
- [x] Pseudonymisation: source IDs → `student_key` via salted hash; mapping table in `restricted` schema
- [x] `etl/validate.py` data-quality rules:
  - score within [0, max_score]
  - dates inside the term
  - no duplicate (student, class_date) attendance rows
  - every enrolment has a matching student and section
  - weeks with zero records per section flagged
- [x] Issues logged to `audit.etl_issues(run_id, rule, severity, row_ref, detail)`; blocking issues fail the run
- [x] Idempotent loads (re-running the same batch doesn't duplicate rows) using `run_id` + upserts
- [x] Generic CSV import template + column mapping config for future real data
- [x] Tests on deliberately dirty fixtures

**Deliverables:** `make load-synthetic`, validation report per run.

**Exit criteria**
- Synthetic data loads without blocking errors
- Injected mess from Phase 1 is detected and reported (not silently dropped)
- Row counts reconcile between CSV and core tables

---

## Phase 3 — Feature pipeline

**Goal:** one row per (student, subject, week) containing only information available up to that week.

**Features** (all computed as of week *k*)

| Group | Features |
|---|---|
| Attendance | rolling 4-wk rate, cumulative rate, 4-wk slope, gap vs cohort median, consecutive absences |
| Assessments | mean score, latest score, 4-wk slope, latest − own baseline (weeks 1–4), within-subject z-score, # assessments taken |
| Assignments | completion rate, # late, mean days late, lateness trend (slope), # missing |
| Activity | weekly clicks, 4-wk slope, drop vs own first 3 weeks, inactivity streak (days) |
| Cross-subject | # subjects with declining scores, mean attendance across all subjects |
| Context | week number, subject difficulty, cohort-week median score (for hard-week context) |

**Tasks**
- [x] `features/build_weekly.sql` using window functions → `features.weekly_snapshot`
- [x] `features/build_features.py` for slopes / z-scores that are easier in Pandas
- [x] Labels table: `features.labels(student_key, section_id, at_risk)` where at_risk = Fail or Withdrawn
- [x] **Leakage guard tests:** for random rows, recompute features from data truncated at week *k* and assert equality
- [x] Handle missing indicators explicitly (e.g. injected missing attendance → missing flag, not zero)
- [x] Feature documentation in `docs/data_dictionary.md`

**Deliverables:** populated `features.weekly_snapshot`, leakage tests, feature dictionary.

**Exit criteria**
- Leakage tests pass
- Feature build for full synthetic term runs in < 2 minutes
- Brief's example student shows: stable attendance features, negative score slope, rising late count

---

## Phase 4 — Risk prediction

**Goal:** calibrated probability of Fail/Withdraw at week *k*, plus a projected final mark.

**Tasks**
- [x] Split strategy: train/validate/test by **cohort or term** (generate 3 synthetic terms with different seeds); never random rows
- [x] Baseline: logistic regression on standardised features
- [x] Main model: XGBoost classifier; class imbalance via `scale_pos_weight`
- [x] Hyperparameter search on validation set (small grid / Optuna)
- [x] Probability calibration (isotonic) on held-out data
- [x] Support bands: High / Medium / Low thresholds chosen for teacher capacity (e.g. top ~10% = High)
- [x] Regressor (XGBoost) for projected final mark with prediction interval (quantile models at 10th/90th)
- [x] Evaluation report:
  - PR-AUC, ROC-AUC, recall@top-10%, precision@top-10%
  - Calibration curve + Brier score
  - **Performance by week** (how early can we detect risk? weeks 4, 6, 8, 10)
  - Per-archetype recall (uses `synthetic_truth`)
  - Robustness check: evaluate on a term generated with different settings (archetype mix, shock rate, noise) than training
- [x] `ml/predict.py` weekly batch → `ml.predictions(prediction_id, student_key, section_id, week, prob, band, projected_mark, pi_low, pi_high, model_version, created_at)`
- [x] Model artifacts versioned in `ml/artifacts/<version>/` with metadata JSON (features, metrics, data run_id)

**Deliverables:** trained models, evaluation report, predictions table filled for all weeks.

**Exit criteria**
- XGBoost beats logistic baseline on PR-AUC
- Calibration acceptable (Brier and curve reviewed)
- Meaningful detection by week 6 (target recall@top-10% agreed after baseline)
- Brief's example archetype flagged before the midterm

---

## Phase 5 — Explainable factors

**Goal:** every prediction comes with short, accurate, human-readable reasons.

**Tasks**
- [x] `ml/explain.py`: SHAP TreeExplainer on each prediction batch
- [x] Store `ml.explanations(prediction_id, feature, raw_value, shap_value, rank)`
- [x] `ml/reasons.yaml`: template per feature, e.g.
  - `score_slope_4w` → "Quiz scores fell {pct}% over the last 4 weeks"
  - `late_count` → "{n} of the last {m} assignments submitted late"
  - `activity_drop` → "Online learning activity down {pct}% vs early term"
- [x] Top 3 risk-increasing reasons + top 2 protective factors ("what's going well")
- [x] Global explanations: SHAP summary plot, feature importance, dependence plots for top features
- [x] **Explanation accuracy check** with `synthetic_truth`: % of flagged students whose top-3 reasons include their true cause (target ≥ 70%)
- [x] Guardrail: reasons never reference demographic attributes (they aren't features anyway — asserted in tests)

**Deliverables:** explanations table, reasons templates, explanation-accuracy report.

**Exit criteria**
- Explanation accuracy target met on synthetic data
- Reasons readable by a non-technical reviewer

---

## ✅ MVP checkpoint (after Phase 5)

Brief requirement: *"Predict risk using at least four academic indicators and provide explainable predictions."*

- [x] Uses attendance, assessments, assignment completion, learning activity (4 indicators)
- [x] Calibrated risk predictions per student×subject×week
- [x] Plain-language explanations per prediction
- [x] Short demo notebook/script showing the brief's example student end to end

---

## Phase 6 — API layer (FastAPI)

**Goal:** a clean service the dashboard (and any future client) uses; no direct DB access from UI.

**Endpoints**
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/sections` | sections for current teacher |
| GET | `/sections/{id}/students?week=` | priority list with band, change, top reasons |
| GET | `/students/{key}/timeline?subject=` | weekly indicators + predictions over time |
| GET | `/students/{key}/explain?subject=&week=` | reasons + SHAP values |
| GET | `/students/{key}/recommendations?subject=` | suggested interventions (Phase 8) |
| POST | `/feedback` | teacher verdict on a prediction (Phase 8) |
| POST | `/interventions` | log action taken (Phase 8) |
| GET | `/subjects/{id}/trends` | cohort trends per week |
| GET | `/fairness/latest` | bias metrics (admin only, Phase 9) |
| GET | `/model/health` | metrics, version, feedback agreement |

**Tasks**
- [x] Routers, Pydantic schemas, DB session handling
- [x] Simple auth: API tokens per demo user with role (teacher / advisor / admin); teacher scoped to own sections
- [x] Every student-level read logged to `audit.access_log`
- [x] OpenAPI docs reviewed; pytest with test DB

**Exit criteria**
- All read endpoints return correct data for seeded test cases
- A teacher token cannot read another teacher's section (test)

---

## Phase 7 — Faculty dashboard (Streamlit)

**Goal:** a teacher can see who needs support this week and why, in two clicks.

**Pages**
1. **My Sections (progress dashboard)**
   - Sortable list: support priority, change vs last week, top 2 reasons, sparkline trends, review status
   - Filters: subject, band, profile, "not yet reviewed"
2. **Student Detail**
   - Header: support priority + projected mark range (no "at-risk" label)
   - Timeline charts: attendance, scores, lateness, activity vs cohort band
   - "Why flagged" reasons + "What's going well"
   - Suggested actions + feedback form (wired in Phase 8)
3. **Subject Trends**
   - Cohort median + percentile ribbons per indicator per week
   - Week × indicator heatmap; hard-week alerts (change-point detection)
   - Share of students flagged per week
4. **Bias & Model Health** (admin, Phase 9)

**Tasks**
- [x] API client module; login screen selecting demo role/user
- [x] Consistent wording guide: "support priority", "suggested check-in", never "at-risk student"
- [x] Week selector to replay the term (great for demos)
- [ ] Usability pass: 2–3 people act as teachers using a task script (script ready in docs/dashboard.md)

**Exit criteria**
- Brief's example student findable from home page in ≤ 2 clicks
- Planted "hard week" visible on Subject Trends

---

## Phase 8 — Intervention recommendation & faculty feedback

**Goal:** turn insight into suggested action, and capture teacher judgement.

**Risk profiles (clustering)**
- [x] `ml/cluster_profiles.py`: GMM (or k-means) on behaviour features of flagged students
- [x] Name clusters by inspection: Disengaging, Content struggle, Time management, Sudden drop
- [x] Validate against `synthetic_truth` (adjusted Rand index / purity)
- [x] Store `ml.profiles(prediction_id, profile, confidence)`

**Intervention playbook**
- [x] `ml/playbook.yaml`: profile + top reasons → actions, each with rationale, e.g.
  - Time management → deadline-planning check-in; staged deadlines
  - Content struggle → tutoring / office hours; targeted practice set
  - Disengaging → personal check-in; peer study group
  - Sudden drop → private wellbeing check-in; referral to student services
- [x] Rules engine returns ranked suggestions with "because …" text
- [x] Playbook editable without retraining

**Faculty feedback**
- [x] Feedback form on Student Detail: Agree / Disagree / Already aware / Not relevant + note
- [x] "Action taken" logging → `ml.interventions(student_key, section_id, type, date, teacher_id, note)`
- [x] `ml.feedback(prediction_id, teacher_id, verdict, note, created_at)`
- [x] Model Health: agreement rate over time, list of "Disagree" cases for review
- [x] Simulated teacher feedback for synthetic demos (agree more often when truth says at-risk)

**Exit criteria**
- Every High/Medium student has ≥ 1 suggestion with a reason
- Feedback and interventions round-trip UI → DB → dashboard

---

## Phase 9 — Bias monitoring & responsible use

**Goal:** demonstrate the system is fair, private and used responsibly — and keeps checking.

**Bias monitoring**
- [x] `ml/fairness.py` with Fairlearn `MetricFrame` by gender, age band, disability, deprivation, commuter
- [x] Metrics per group: flag rate, recall (miss rate), false-positive rate, calibration, mean predicted vs actual
- [x] Proxy audit: correlation / mutual information between each feature and protected attributes
- [x] Results to `ml.fairness_runs(run_id, model_version, group_attr, group, metric, value)`; run on every retrain + weekly
- [x] Alert thresholds (e.g. recall gap > 0.10) highlighted on admin page
- [x] **Proof test:** generate with `--bias on`; monitor must detect the commuter disparity; document mitigation (reweighting / threshold adjustment / dropping proxy feature) and re-measure

**Responsible use & privacy**
- [x] Demographics never used as model inputs (enforced by test on feature list)
- [x] Role-based access in API + dashboard; restricted schema grants in Postgres
- [x] Access audit log viewable by admin
- [x] Predictions expire / are recomputed weekly; no permanent "risk status" stored on students
- [x] Students never see scores; wording guide applied everywhere
- [x] `docs/model_card.md`: intended use, out-of-scope uses (grading, discipline, admissions), data, metrics, fairness results, limitations
- [x] `docs/responsible_use.md`: human-in-the-loop policy, escalation, data retention

**Exit criteria**
- Injected bias detected and mitigation documented with before/after metrics
- Model card and responsible-use docs complete

---

## Phase 10 — Enhancements

**Goal:** the three enhancements from the brief.

**Time-series progress**
- [x] Student trajectory view: risk probability over weeks with annotations (interventions, hard weeks)
- [x] Optional sequence model comparison (e.g. features over last N weeks, or simple GRU) vs snapshot model

**Intervention effectiveness tracking**
- [x] Synthetic: simulate intervention effects per type (e.g. tutoring raises affinity for content-struggle students)
- [x] Compare intervened vs matched non-intervened students (propensity score matching on pre-intervention features)
- [x] Report: change in trajectory after intervention, per intervention type, with confidence intervals and an "associational, not causal" caveat
- [x] Dashboard panel: "What has worked for similar students"

**Personalised learning recommendations**
- [x] Map weak assessment topics → resources (topic tagging in synthetic assessments)
- [x] Student-specific study suggestions for the teacher to share (teacher stays the gatekeeper)

**Exit criteria**
- Each enhancement demoable with synthetic data; caveats documented

---

## Phase 11 — Hardening & delivery

**Tasks**
- [x] Test coverage on ETL, features (leakage), API auth and fairness: [fresh-run evidence](docs/test_evidence.md).
- [ ] One-command demo: `make demo` → db reset, generate, load, features, train, predict, start API + dashboard
- [x] README: local setup, architecture flow and commands for the demo.
- [x] [Live demo runbook](docs/final_demo.md) and repeatable HTTP smoke checks.
- [x] [Final report](docs/final_report.md): problem, data, method, results, limitations and responsible use.
- [x] Presentation slides prepared for the project review.

**Exit criteria**
- Fresh clone: the documented setup and demo pass end to end. The one-command wrapper remains open.
- Report and slides complete; presenter rehearsal remains a team task.

---

## Cross-cutting principles

- **Teacher support, never student labelling** — wording, access and storage all enforce this.
- **No leakage** — time-aware features and splits, tested.
- **Measured honesty** — synthetic answer key used to measure explanation and profile accuracy, not just prediction metrics.
- **Reproducibility** — seeds, versioned models, data `run_id`s.
- **Small, demoable increments** — every phase ends with something that runs.

## Risks & mitigations

| Risk | Mitigation |
|---|---|
| Synthetic data too easy / unrealistic | Target bands for correlations and outcome mix; difficulty sanity check; noise knobs; robustness term with shifted settings |
| Data leakage inflates metrics | Week-truncation tests; cohort/term splits |
| Explanations look plausible but are wrong | Explanation-accuracy metric vs answer key |
| Hidden bias via proxies | Proxy audit + injected-bias proof test |
| Over-trust by teachers | Calibrated probabilities, ranges, "suggested" wording, feedback loop |
| Scope creep | Phase exit criteria; MVP checkpoint after Phase 5 |

## Progress tracker

- [x] Phase 0 — Setup & foundations (PG 18 + Python 3.13 used; `python tasks.py` mirrors make)
- [x] Phase 1 — Synthetic data generator (seed 42: fail+withdraw 24.4%, att↔mark r=0.49, naive AUC 0.94)
- [x] Phase 2 — Data integration (ETL) (all injected mess detected; CSV/raw/core reconcile; re-load idempotent)
- [x] Phase 3 — Feature pipeline (36 features, 13 s/term, leakage tests at weeks 3/6/10 + planted-leak check)
- [x] Phase 4 — Risk prediction (v1 test: PR-AUC 0.827 vs logistic 0.812, ECE 0.011, wk-6 recall@top25% 0.73, brief example 80% flagged in wk 7)
- [x] Phase 5 — Explainability (accuracy 87.9% vs 70% target; time-management 50% — model leans on marks, see docs/explainability.md)
- [x] MVP checkpoint (docs/mvp_demo.md)
- [x] Phase 6 — API layer (8 read endpoints, token auth + role scoping, access log; Phase 8/9 endpoints come with those phases)
- [x] Phase 7 — Faculty dashboard (usability pass with real people still to do; script in docs/dashboard.md)
- [x] Phase 8 — Interventions & feedback (profiles match true cause 52.5% vs ~25% chance — a hint; every flagged student gets ≥1 suggestion; feedback/actions round-trip)
- [x] Phase 9 — Bias monitoring & responsible use (no alerts on 4 unbiased terms; planted commuter bias caught by the proxy audit; mitigation re-measured on a held-out cohort; thin margin noted)
- [x] Phase 10 — Enhancements (trajectory view; windowed model adds nothing; matched effects biased vs planted truth, shown as weak evidence; study suggestions 80% precise)
- [ ] Phase 11 — Hardening & delivery
