# CSV Import (ETL)

`etl/load_synthetic.py` loads a folder of CSVs into Postgres in this order:

```
CSV files ──mapping──▶ raw.* (all text, as received) ──validate──▶ pseudonymise ──upsert──▶ core.* / restricted.*
                                         │
                                         └──▶ audit.etl_issues + audit.etl_runs + a Markdown report
```

The same loader handles synthetic runs and a real institution's export. Only the mapping file changes.

```bash
python tasks.py load-synthetic                              # newest run in data/synthetic/
python tasks.py load-synthetic data/synthetic/<run_id>
python -m etl.load_synthetic <export_dir> --mapping etl/mappings/my_college.yaml
```

The exit code is 0 on success and 1 if the run had blocking issues. The report is printed and saved to `data/etl_reports/<run_id>.md`.

## Runs, batches and idempotency

- **batch_id** identifies the source data: `run_id` from `manifest.json`, or the folder name.
- **run_id** identifies one execution: `<batch_id>@<UTC timestamp>`. Every execution gets a row in `audit.etl_runs` with its status, per-table row reconciliation and issue summary.
- Re-loading a batch replaces its `raw.*` rows (keyed by `_batch_id`) and **upserts** core rows by primary key. A row is updated only when a value actually changed, so a re-run reports 0 inserted and 0 updated and duplicates nothing.
- A blocking issue rolls back the core transaction. Core is left exactly as it was, while the raw rows, the issues and the failed run record are kept for diagnosis.

## Pseudonymisation

Source student IDs never reach `core`. Each is replaced by `student_key` = the first 24 hex characters of HMAC-SHA256(`PSEUDONYM_SALT`, source_id). The secret salt lives in `.env`. The only link back to a real identity is `restricted.student_id_map`. Keep the salt stable, because changing it re-keys every student.

## Mapping file

See [`etl/mappings/institution_template.yaml`](../etl/mappings/institution_template.yaml) for a fully commented example. Key settings:

| Key | Meaning |
|---|---|
| `timezone` | applied to timestamps without a UTC offset |
| `date_formats`, `timestamp_formats` | tried in order; values not in the first format are logged as `info` |
| `present_values` | source codes meaning present / absent (e.g. `P` / `A`) |
| `terms` | `from_manifest: true` (synthetic) or an explicit `list` of `{term, start_date (Monday), weeks}` |
| `tables.<t>.file` | CSV file name |
| `tables.<t>.columns` | canonical column → source header (omit when headers already match) |
| `tables.<t>.values` | recode source values, e.g. `{status: {"Submitted Late": late}}` |
| `tables.<t>.required` | `false` lets a table be absent (default: required, except outcomes and demographics) |

## Canonical files

Types are checked during validation. `*` marks a required value.

| Table | Columns |
|---|---|
| teachers | teacher_id\*, name\*, role\* (`teacher` / `advisor` / `admin`) |
| students | student_id\*, cohort\*, programme\*, year\* (1–6) |
| subjects | subject_id\*, name\*, department\*, difficulty\* (number) |
| sections | section_id\*, subject_id\*, term\* (must be in the term calendar), teacher_id\* |
| enrolments | student_id\*, section_id\* |
| attendance | student_id\*, section_id\*, class_date\* (date), present (blank = not recorded) |
| assessments | student_id\*, section_id\*, assessment_id\*, week\* (integer), type\* (`quiz` / `midterm` / `final`), score, max_score\* |
| assignments | assignment_id\*, section_id\*, due_at\* (timestamp), weight\* (0–1) |
| submissions | student_id\*, assignment_id\*, submitted_at (blank if missing), grade (0–100), status\* (`on_time` / `late` / `missing`) |
| activity | student_id\*, section_id\*, activity_date\* (date), clicks\*, minutes\* (integers ≥ 0) |
| outcomes *(optional)* | student_id\*, section_id\*, final_mark (0–100), result\* (`Distinction` / `Pass` / `Fail` / `Withdrawn`) |
| demographics *(optional, restricted)* | student_id\*, gender, age_band, disability, deprivation_band (1–5), commuter |

## Validation rules

Every affected row is recorded in `audit.etl_issues`, with its source line number in `row_ref`. Nothing is dropped silently.

| Severity | Effect | Rules |
|---|---|---|
| **blocking** | run fails; core untouched | `missing_file`, `missing_column`, `empty_file`, `reject_rate_exceeded` (> 5% of a table's rows rejected), `reconciliation_failed`, `core_load_failed` |
| **error** | row rejected | `missing_value`, `unparseable_date`, `unparseable_timestamp`, `not_a_number`, `invalid_category`, `out_of_range` (year, weight, max_score, clicks), `date_outside_term`, `week_outside_term`, `orphan_row` (unknown student/section/subject/teacher/assignment), `not_enrolled`, `unknown_term` |
| **error** | value set to NULL, row kept | `score_out_of_range` (score outside [0, max_score]), `out_of_range` (grade, final_mark, deprivation_band), `unrecognised_value` |
| **warning** | kept or resolved | `duplicate_row` (exact repeat dropped), `conflicting_duplicate` (same key but different values: one row kept, with attendance `present` set to NULL rather than guessed), `value_not_recorded` (blank attendance or score kept as NULL, never treated as absent or zero), `marks_missing_for_assessment` (a whole assessment blank for a section), `status_inconsistent` (status vs timestamps), `date_outside_term` (due date / submission well outside the term), `section_week_no_records` (a section with no attendance or activity in a week) |
| **info** | normalised | `date_format_normalised`, `timestamp_format_normalised`, `column_ignored` |

## Reconciliation

For every table the run records and checks:

```
raw rows    == CSV rows
clean rows  == CSV rows − duplicates − rejected
rows in core matching this batch == clean rows
```

Any mismatch is a blocking `reconciliation_failed` and the core transaction is rolled back.

## Seed-42 synthetic batch

Every problem injected by the generator (see `manifest.json → mess`) is detected:

| Injected | Detected as |
|---|---|
| 6,370 blank attendance marks | `value_not_recorded` (6,393 = 6,370 + blanks copied by duplicate rows) |
| 10,618 `DD/MM/YYYY` dates | `date_format_normalised` (10,660, likewise) |
| 1,019 `DD/MM/YYYY HH:MM` timestamps | `timestamp_format_normalised` (1,019) |
| 1 section with blank Q05 marks (49 rows) | `marks_missing_for_assessment` (1 issue, 49 rows) |
| 8 scores entered ×10 | `score_out_of_range` (8, set NULL) |
| 1,061 exact and 5 conflicting attendance duplicates | `duplicate_row` (1,061), `conflicting_duplicate` (5) |
| 15 duplicate submissions | `duplicate_row` (15) |
