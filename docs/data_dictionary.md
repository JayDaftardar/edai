# LearnPulse — Data Dictionary (draft, Phase 10)

Source of truth for table definitions: [`db/schema.sql`](../db/schema.sql).
Feature tables (`features.*`) and ML tables (`ml.*`) are added in Phases 3–8.

## Schemas

| Schema | Purpose | Who reads it |
|---|---|---|
| `raw` | Landing tables for CSV loads, as received (Phase 2) | ETL only |
| `core` | Cleaned, pseudonymised academic data | ETL, feature pipeline, API |
| `features` | Weekly student×subject snapshots, labels (Phase 3) | ML |
| `ml` | Predictions, explanations, profiles, feedback, interventions | API |
| `audit` | ETL issues, access logs | Admin |
| `restricted` | Protected attributes, ID mapping | Fairness audits only — **never** model inputs |

## Identifiers

- `student_key` — pseudonymous student ID: first 24 hex chars of HMAC-SHA256(`PSEUDONYM_SALT`, source ID). The source→key mapping lives only in `restricted.student_id_map`.
- `section_id` — one subject taught by one teacher in one term. Most indicator tables are keyed by (`student_key`, `section_id`).

## core tables

### core.teachers
| Column | Type | Notes |
|---|---|---|
| teacher_id | text PK | |
| name | text | |
| role | text | `teacher` \| `advisor` \| `admin` — drives API access scope |

### core.students
| Column | Type | Notes |
|---|---|---|
| student_key | text PK | pseudonymous |
| cohort | text | intake year, e.g. `2026` |
| programme | text | |
| year | smallint | year of study, 1–6 |

### core.terms
Term calendar, used to turn dates into term weeks.

| Column | Type | Notes |
|---|---|---|
| term | text PK | e.g. `2026-T1` |
| start_date | date | Monday of week 1 |
| weeks | smallint | teaching weeks; week *k* = days since start_date ÷ 7 + 1 |

### core.subjects
| Column | Type | Notes |
|---|---|---|
| subject_id | text PK | |
| name | text | |
| department | text | |
| difficulty | numeric | relative difficulty, higher = harder |

### core.sections
| Column | Type | Notes |
|---|---|---|
| section_id | text PK | |
| subject_id | text FK → subjects | |
| term | text FK → terms | e.g. `2026-T1` |
| teacher_id | text FK → teachers | |

### core.enrolments
| Column | Type | Notes |
|---|---|---|
| student_key | text FK → students | PK part |
| section_id | text FK → sections | PK part |

### core.attendance — *indicator 1*
| Column | Type | Notes |
|---|---|---|
| student_key, section_id | FK → enrolments | |
| class_date | date | PK part; one row per student per class |
| present | boolean | `NULL` = not recorded (distinct from absent) |

### core.assessments — *indicator 2*
| Column | Type | Notes |
|---|---|---|
| student_key, section_id | FK → enrolments | |
| assessment_id | text | PK part |
| week | smallint | term week the assessment was taken |
| type | text | `quiz` \| `midterm` \| `final` |
| score | numeric | `NULL` = mark not recorded; DB enforces 0 ≤ score ≤ max_score |
| max_score | numeric | > 0 |

### core.assignments
| Column | Type | Notes |
|---|---|---|
| assignment_id | text PK | |
| section_id | text FK → sections | |
| due_at | timestamptz | |
| weight | numeric | share of final mark, 0–1 |

### core.submissions — *indicator 3*
| Column | Type | Notes |
|---|---|---|
| student_key | text FK → students | PK part |
| assignment_id | text FK → assignments | PK part |
| submitted_at | timestamptz | `NULL` when missing |
| grade | numeric | |
| status | text | `on_time` \| `late` \| `missing` |

### core.activity — *indicator 4*
| Column | Type | Notes |
|---|---|---|
| student_key, section_id | FK → enrolments | |
| activity_date | date | PK part; daily aggregate |
| clicks | integer | ≥ 0, LMS interactions |
| minutes | integer | ≥ 0, time on LMS |

### core.outcomes
Training labels only — never a model input.

| Column | Type | Notes |
|---|---|---|
| student_key, section_id | FK → enrolments | PK |
| final_mark | numeric | 0–100 |
| result | text | `Distinction` \| `Pass` \| `Fail` \| `Withdrawn` |

## restricted tables

### restricted.demographics
Used only for bias monitoring (Phase 9). Not joined into features; tests will enforce this.

| Column | Type | Notes |
|---|---|---|
| student_key | text PK FK → students | |
| gender | text | |
| age_band | text | e.g. `18-20`, `21-24`, `25+` |
| disability | boolean | |
| deprivation_band | smallint | 1 (most deprived) – 5 |
| commuter | boolean | |

### restricted.student_id_map
| Column | Type | Notes |
|---|---|---|
| source_id | text PK | ID from the source system |
| student_key | text unique | key used everywhere else |
| first_seen | timestamptz | |

## features tables

Built by `python tasks.py features` ([features/build_weekly.sql](../features/build_weekly.sql) +
[features/build_features.py](../features/build_features.py)) in about 13 s per term.

### features.weekly_snapshot
One row per student × section × term week (PK `student_key, section_id, week`; plus `subject_id`, `term`).
**Every value uses only information available by the end of that week**: week *k* covers days
[start + 7(k−1), start + 7k), and its cutoff is local midnight at start + 7k (`INSTITUTION_UTC_OFFSET`).
`tests/test_features.py` enforces this by deleting everything after week *k* (including outcomes and final
submission statuses), rebuilding, and asserting identical rows for weeks ≤ *k*.

Missing data stays missing (NaN). Blank attendance marks are excluded from rates and counted in
`att_unrecorded_share`; slopes need at least 2 data points.

| Group | Feature | Definition |
|---|---|---|
| Attendance | att_rate_4w | attended ÷ recorded classes, last 4 weeks |
| | att_rate_cum | attended ÷ recorded classes, term to date |
| | att_slope_4w | OLS slope of weekly attendance rate over the last 4 weeks |
| | att_gap_section | att_rate_cum − section median that week |
| | consec_absences | current run of consecutive recorded absences |
| | att_unrecorded_share | 1 − recorded ÷ classes held (classes held = dates with any register entry) |
| Assessments | score_mean | mean score fraction (score ÷ max) to date |
| | score_latest | most recent weekly mean score fraction |
| | score_slope_4w | OLS slope of weekly mean score over the last 4 weeks |
| | score_vs_baseline | mean score last 4 weeks − own mean in weeks 1–4 |
| | score_z_mean | mean within-assessment z-score (vs all students taking that subject's assessment) |
| | score_vs_subject | score_mean − subject median that week |
| | assessments_taken / assessments_missed | count taken; count held in the section but not taken |
| Assignments | n_due | assignments due before the cutoff |
| | completion_rate | due assignments submitted before the cutoff ÷ n_due |
| | n_late | submitted after their due time (and before the cutoff) |
| | mean_days_late | mean days late over late submissions (0 if none) |
| | n_missing | due but not submitted by the cutoff (may still arrive late) |
| | overdue_days_max | longest current overdue period, days |
| | lateness_slope | slope of days late (negative = early) across submitted assignments, in due order |
| | grade_mean | mean grade of work submitted by the cutoff |
| Activity | clicks_wk, minutes_wk, active_days_wk | LMS activity in the week |
| | clicks_4w_mean | mean weekly clicks over the last 4 weeks |
| | clicks_slope_4w | slope of log(1 + weekly clicks) over the last 4 weeks |
| | clicks_drop | mean clicks (this + last week) ÷ own weekly mean in weeks 1–3 − 1 |
| | inactivity_days | days since the last LMS activity at the end of the week |
| Cross-subject | n_subjects_declining | the student's subjects with score_slope_4w < −0.02 |
| | att_rate_all_subjects | mean att_rate_cum over the student's subjects |
| | n_missing_all_subjects | n_missing summed over the student's subjects |
| Context | week | term week |
| | subject_difficulty | from core.subjects |
| | subject_week_median_pct | subject median score in this week's assessments (hard-week signal) |
| | subject_median_score | subject median of score_mean that week |

Final submission `status` is never read. Whether an overdue assignment ends up "late" or "missing" is
only known later, so the features derive both from timestamps against the cutoff.

### features.labels
| Column | Notes |
|---|---|
| student_key, section_id | PK |
| term | |
| result, final_mark | from core.outcomes |
| at_risk | `result IN ('Fail', 'Withdrawn')`, the classifier target |

## ml tables

### ml.predictions
Written by `python tasks.py predict`, one row per model version × student × section × week.

| Column | Notes |
|---|---|
| prob | calibrated probability of Fail or Withdraw |
| band | `High` / `Medium` / `Low` support priority (thresholds fixed at training time) |
| projected_mark, pi_low, pi_high | median and 10th / 90th percentile projected final mark |
| model_version, created_at | artifact in `ml/artifacts/<model_version>/` |

### ml.explanations
Plain-language reasons per prediction (Phase 5): up to 3 `risk` and 2 `protective` rows per `prediction_id`
(FK → ml.predictions, ON DELETE CASCADE). See [explainability.md](explainability.md) and
[`ml/reasons.yaml`](../ml/reasons.yaml).

| Column | Notes |
|---|---|
| prediction_id, direction, rank | PK; direction `risk` ("why flagged") or `protective` ("what's going well") |
| factor | reason group from reasons.yaml (e.g. `attendance`, `lateness`); context features are never shown |
| feature, raw_value | the factor's most influential feature and its value, which the text is written from |
| shap_value | factor total TreeSHAP contribution (log-odds); positive raises risk |
| reason | rendered text, e.g. "2 of 2 assignments submitted late" |

### ml.fairness_runs, ml.fairness_alerts, ml.proxy_audit
Fairness monitoring results (Phase 9, aggregates only; see [fairness.md](fairness.md)). A run is identified by
`run_id` = `<model_version>:<term>:<scenario>@<UTC timestamp>`.

| Table | Holds |
|---|---|
| `ml.fairness_runs` | per run, attribute (`gender`, `age_band`, `disability`, `deprivation_band`, `commuter`), group and metric: `flag_rate`, `recall`, `miss_rate`, `fpr`, `precision`, `mean_pred`, `observed_rate`, `calibration_gap`, `*_gap_vs_rest` with `*_gap_lo` / `*_gap_hi` (family-wise 95% interval), `n_enrol`; plus `scenario` (`monitor`, `bias-on`, `bias-on + mitigation`, held-out variants) and `weeks` pooled |
| `ml.fairness_alerts` | alerts raised: `metric` (`flag_rate_gap`, `recall_gap`, `fpr_gap`, `calibration_gap`, `proxy_smd`, `proxy_joint_auc`), `gap`, `threshold`, `detail` |
| `ml.proxy_audit` | per model input and attribute: `smd`, `abs_corr`, `mutual_info`; per attribute: `joint_auc` of all inputs |

### core.assessment_topics
Which topic a quiz covers (Phase 10): `subject_id`, `assessment_id` (PK together), `topic`. Optional: only present for
runs generated with topics or exported by a source that tags quizzes.

### ml.intervention_effects
Matched comparisons of students who received an action with similar students who did not (Phase 10, associational;
see [intervention_effectiveness.md](intervention_effectiveness.md)): `run_id`, `term`, `model_version`, `action`
(playbook id or `any`), `profile` (`All`, a behaviour profile or `Not flagged`), `outcome` (`final_mark`,
`at_risk_pct`, `risk_change`), `n_treated`, `n_pairs`, `estimate`, `ci_low`, `ci_high`. Only the latest run per
term and model version is kept.

### ml.intervention_truth, ml.topic_truth
Synthetic answer keys for the enhancements (evaluation only; never readable by the API or audit roles):
the expected effect of each logged action on final mark and on the chance of Fail or Withdraw, and each student's
hidden strength per topic.

### ml.profiles
Behaviour profile per High/Medium prediction (Phase 8, [profiles.md](profiles.md)): `prediction_id` (PK, FK →
predictions, cascade), `profile` (`Content struggle` / `Time management` / `Disengaging` / `Sudden drop`),
`confidence` (0–1).

### ml.feedback
Teacher judgement (Phase 8): `student_key`, `section_id`, `week`, `model_version`, `prediction_id` (FK, set NULL
when predictions are recomputed), `support_priority` and `probability` as shown, `teacher_id`, `verdict`
(`agree` / `disagree` / `already_aware` / `not_relevant`), `note`, `simulated`, `created_at`.

### ml.interventions
Actions logged (Phase 8): `student_key`, `section_id`, `week`, `action` (playbook id or `other`), `action_date`,
`teacher_id`, `note`, `simulated`, `created_at`.

### ml.synthetic_truth
Answer key from the synthetic generator, for evaluation only (never a model input). See [synthetic_data.md](synthetic_data.md).

| Column | Notes |
|---|---|
| student_key, section_id | PK, FK → enrolments |
| subject_id, archetype, primary_cause | cause ∈ `none` / `content` / `time_management` / `disengagement` / `shock` |
| onset_week, withdraw_week, shock_week, shock_severity | timing of the hidden cause |
| struggle_subject, hard_week | content-struggle flag; the subject's cohort-wide hard week |
| ability, engagement, organisation, affinity | hidden traits |

## audit tables

### audit.etl_runs
One row per ETL execution: `run_id` (`<batch_id>@<UTC timestamp>`), `batch_id`, `source_dir`, `mapping`, `started_at`, `finished_at`, `status` (`running` / `succeeded` / `failed`), `row_counts` (jsonb reconciliation per table), `issue_summary` (jsonb).

### audit.etl_issues
One row per data-quality issue: `run_id`, `table_name`, `rule`, `severity` (`blocking` / `error` / `warning` / `info`), `row_ref` (source line, or section/week for aggregates), `detail`, `n_rows`. The rules are listed in [csv_import.md](csv_import.md).

### audit.access_log
One row per student-level API read (Phase 6): `at`, `user_id`, `role`, `method`, `path`, `section_id`,
`student_key` (null for list reads), `n_students` (size of a list read), `status`.

### core.api_tokens
API tokens (Phase 6): `token_hash` (SHA-256, PK; the token itself is never stored), `teacher_id` → teachers,
`label`, `created_at`, `revoked_at`. Created by [db/migrations/001_api.sql](../db/migrations/001_api.sql).

## Database roles (Phase 9)

| Role | Used by | Access |
|---|---|---|
| `learnpulse_app` | owner; ETL, features, training | everything it created |
| `learnpulse_api` | API and dashboard | read core, features, ml, audit; insert `ml.feedback`, `ml.interventions`, `audit.access_log`; **no** `restricted.*`, `raw.*`, `ml.synthetic_truth` |
| `learnpulse_audit` | fairness job | read core, features, ml and `restricted.demographics`; insert fairness tables; **no** `restricted.student_id_map`, tokens, `audit.*`, raw |

Grants live in [db/migrations/003_fairness_and_privileges.sql](../db/migrations/003_fairness_and_privileges.sql).

## raw tables
`raw.<table>` mirrors each canonical CSV with every column as text, plus `_batch_id` and `_row_num` (line number in the source file). Rows are replaced per batch on reload.

## Brief indicator coverage

| Brief indicator | Table |
|---|---|
| Attendance | `core.attendance` |
| Assessments | `core.assessments` |
| Assignment completion | `core.assignments` + `core.submissions` |
| Learning activity | `core.activity` |
