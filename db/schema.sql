-- LearnPulse database schema.
-- Applied by `make db-reset` (drops and recreates every schema below).
--
-- Schemas
--   raw         landing tables for CSV loads (Phase 2)
--   core        cleaned, pseudonymised academic data
--   features    weekly feature snapshots and labels (Phase 3)
--   ml          predictions, explanations, profiles, feedback (Phase 4+)
--   audit       ETL issues and access logs (Phase 2, 6)
--   restricted  protected attributes; never joined into model features

CREATE SCHEMA raw;
CREATE SCHEMA core;
CREATE SCHEMA features;
CREATE SCHEMA ml;
CREATE SCHEMA audit;
CREATE SCHEMA restricted;

-- ---------------------------------------------------------------------------
-- core: reference data
-- ---------------------------------------------------------------------------

CREATE TABLE core.teachers (
    teacher_id  text PRIMARY KEY,
    name        text NOT NULL,
    role        text NOT NULL CHECK (role IN ('teacher', 'advisor', 'admin'))
);

CREATE TABLE core.students (
    student_key text PRIMARY KEY,          -- salted hash of source ID (Phase 2)
    cohort      text NOT NULL,             -- e.g. '2026'
    programme   text NOT NULL,
    year        smallint NOT NULL CHECK (year BETWEEN 1 AND 6)
);

CREATE TABLE core.terms (
    term        text PRIMARY KEY,
    start_date  date NOT NULL,             -- Monday of week 1
    weeks       smallint NOT NULL CHECK (weeks BETWEEN 1 AND 52),
    CHECK (extract(isodow FROM start_date) = 1)
);

CREATE TABLE core.subjects (
    subject_id  text PRIMARY KEY,
    name        text NOT NULL,
    department  text NOT NULL,
    difficulty  numeric(4, 2) NOT NULL     -- latent difficulty, higher = harder
);

CREATE TABLE core.sections (
    section_id  text PRIMARY KEY,
    subject_id  text NOT NULL REFERENCES core.subjects,
    term        text NOT NULL REFERENCES core.terms,  -- e.g. '2026-T1'
    teacher_id  text NOT NULL REFERENCES core.teachers
);
CREATE INDEX ON core.sections (teacher_id);
CREATE INDEX ON core.sections (subject_id, term);

CREATE TABLE core.enrolments (
    student_key text NOT NULL REFERENCES core.students,
    section_id  text NOT NULL REFERENCES core.sections,
    PRIMARY KEY (student_key, section_id)
);
CREATE INDEX ON core.enrolments (section_id);

-- ---------------------------------------------------------------------------
-- core: the four academic indicators
-- ---------------------------------------------------------------------------

-- Indicator 1: attendance
CREATE TABLE core.attendance (
    student_key text NOT NULL,
    section_id  text NOT NULL,
    class_date  date NOT NULL,
    present     boolean,                   -- NULL = not recorded (kept distinct from absent)
    PRIMARY KEY (student_key, section_id, class_date),
    FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments
);

-- Indicator 2: assessments (quizzes, midterm, final exam)
CREATE TABLE core.assessments (
    student_key   text NOT NULL,
    section_id    text NOT NULL,
    assessment_id text NOT NULL,
    week          smallint NOT NULL CHECK (week BETWEEN 1 AND 52),
    type          text NOT NULL CHECK (type IN ('quiz', 'midterm', 'final')),
    score         numeric(6, 2),           -- NULL = mark not recorded
    max_score     numeric(6, 2) NOT NULL CHECK (max_score > 0),
    PRIMARY KEY (student_key, section_id, assessment_id),
    FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments,
    CHECK (score IS NULL OR score BETWEEN 0 AND max_score)
);

-- Indicator 3: assignment completion
CREATE TABLE core.assignments (
    assignment_id text PRIMARY KEY,
    section_id    text NOT NULL REFERENCES core.sections,
    due_at        timestamptz NOT NULL,
    weight        numeric(5, 4) NOT NULL CHECK (weight BETWEEN 0 AND 1)
);
CREATE INDEX ON core.assignments (section_id);

CREATE TABLE core.submissions (
    student_key   text NOT NULL REFERENCES core.students,
    assignment_id text NOT NULL REFERENCES core.assignments,
    submitted_at  timestamptz,             -- NULL when missing
    grade         numeric(6, 2),
    status        text NOT NULL CHECK (status IN ('on_time', 'late', 'missing')),
    PRIMARY KEY (student_key, assignment_id)
);

-- Indicator 4: learning activity (VLE / LMS)
CREATE TABLE core.activity (
    student_key   text NOT NULL,
    section_id    text NOT NULL,
    activity_date date NOT NULL,
    clicks        integer NOT NULL CHECK (clicks >= 0),
    minutes       integer NOT NULL CHECK (minutes >= 0),
    PRIMARY KEY (student_key, section_id, activity_date),
    FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments
);

-- ---------------------------------------------------------------------------
-- core: outcomes (training labels only; never a model input)
-- ---------------------------------------------------------------------------

CREATE TABLE core.outcomes (
    student_key text NOT NULL,
    section_id  text NOT NULL,
    final_mark  numeric(5, 2) CHECK (final_mark BETWEEN 0 AND 100),
    result      text NOT NULL CHECK (result IN ('Distinction', 'Pass', 'Fail', 'Withdrawn')),
    PRIMARY KEY (student_key, section_id),
    FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments
);

-- ---------------------------------------------------------------------------
-- restricted: protected attributes for fairness audits only (Phase 9)
-- ---------------------------------------------------------------------------

CREATE TABLE restricted.demographics (
    student_key      text PRIMARY KEY REFERENCES core.students,
    gender           text,
    age_band         text,
    disability       boolean,
    deprivation_band smallint CHECK (deprivation_band BETWEEN 1 AND 5),  -- 1 = most deprived
    commuter         boolean
);

-- Source student ID -> pseudonymous key (HMAC-SHA256 with a secret salt). The only way back
-- to a real identity, so it lives here and nowhere else.
CREATE TABLE restricted.student_id_map (
    source_id   text PRIMARY KEY,
    student_key text NOT NULL UNIQUE,
    first_seen  timestamptz NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- features: labels (features.weekly_snapshot is created by features/build_features.py
-- from its FEATURES list, so the column set always matches the code)
-- ---------------------------------------------------------------------------

CREATE TABLE features.labels (
    student_key text NOT NULL,
    section_id  text NOT NULL,
    term        text NOT NULL REFERENCES core.terms,
    result      text NOT NULL,
    final_mark  numeric(5, 2),
    at_risk     boolean NOT NULL,              -- result is Fail or Withdrawn
    PRIMARY KEY (student_key, section_id),
    FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments
);

-- ---------------------------------------------------------------------------
-- ml: predictions (Phase 4)
-- ---------------------------------------------------------------------------

CREATE TABLE ml.predictions (
    prediction_id  bigserial PRIMARY KEY,
    student_key    text NOT NULL,
    section_id     text NOT NULL,
    term           text NOT NULL,
    week           smallint NOT NULL,
    prob           real NOT NULL,          -- calibrated probability of Fail or Withdraw
    band           text NOT NULL CHECK (band IN ('High', 'Medium', 'Low')),
    projected_mark real,
    pi_low         real,                   -- 10th percentile projected mark
    pi_high        real,                   -- 90th percentile projected mark
    model_version  text NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (model_version, student_key, section_id, week),
    FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments
);
CREATE INDEX ON ml.predictions (section_id, week);
CREATE INDEX ON ml.predictions (term, week, model_version);

-- Phase 5: plain-language reasons per prediction (factor-level SHAP; see ml/reasons.yaml)
CREATE TABLE ml.explanations (
    prediction_id bigint NOT NULL REFERENCES ml.predictions ON DELETE CASCADE,
    direction     text NOT NULL CHECK (direction IN ('risk', 'protective')),
    rank          smallint NOT NULL,
    factor        text NOT NULL,
    feature       text NOT NULL,           -- most influential feature in the factor; the reason's source
    raw_value     real,                    -- that feature's value
    shap_value    real NOT NULL,           -- factor total, log-odds
    reason        text NOT NULL,
    PRIMARY KEY (prediction_id, direction, rank)
);

-- ---------------------------------------------------------------------------
-- ml: synthetic answer key (evaluation only; never a model input)
-- ---------------------------------------------------------------------------

CREATE TABLE ml.synthetic_truth (
    student_key      text NOT NULL,
    section_id       text NOT NULL,
    subject_id       text NOT NULL,
    archetype        text NOT NULL,
    primary_cause    text NOT NULL,
    onset_week       smallint,
    withdraw_week    smallint,
    struggle_subject boolean NOT NULL,
    hard_week        smallint,
    ability          real,
    engagement       real,
    organisation     real,
    affinity         real,
    shock_week       smallint,
    shock_severity   real,
    PRIMARY KEY (student_key, section_id),
    FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments
);

-- ---------------------------------------------------------------------------
-- audit: ETL runs and data-quality issues
-- ---------------------------------------------------------------------------

CREATE TABLE audit.etl_runs (
    run_id        text PRIMARY KEY,         -- <batch_id>@<UTC timestamp>
    batch_id      text NOT NULL,            -- the source batch (synthetic run_id or export name)
    source_dir    text NOT NULL,
    mapping       text NOT NULL,
    started_at    timestamptz NOT NULL DEFAULT now(),
    finished_at   timestamptz,
    status        text NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
    row_counts    jsonb,                    -- per-table reconciliation
    issue_summary jsonb
);
CREATE INDEX ON audit.etl_runs (batch_id);

-- severity: blocking = run fails, nothing reaches core; error = row rejected or value nulled;
--           warning = kept or resolved but suspicious; info = harmless normalisation
CREATE TABLE audit.etl_issues (
    issue_id   bigserial PRIMARY KEY,
    run_id     text NOT NULL REFERENCES audit.etl_runs ON DELETE CASCADE,
    table_name text NOT NULL,
    rule       text NOT NULL,
    severity   text NOT NULL CHECK (severity IN ('blocking', 'error', 'warning', 'info')),
    row_ref    text,                        -- e.g. 'line 1043', or 'section MATH101-...' for aggregates
    detail     text,
    n_rows     integer NOT NULL DEFAULT 1   -- >1 for aggregated issues
);
CREATE INDEX ON audit.etl_issues (run_id, severity);

-- ---------------------------------------------------------------------------
-- raw: CSV rows exactly as received (all text), after column mapping
-- ---------------------------------------------------------------------------

CREATE TABLE raw.teachers     (_batch_id text NOT NULL, _row_num int NOT NULL,
    teacher_id text, name text, role text);
CREATE TABLE raw.students     (_batch_id text NOT NULL, _row_num int NOT NULL,
    student_id text, cohort text, programme text, year text);
CREATE TABLE raw.subjects     (_batch_id text NOT NULL, _row_num int NOT NULL,
    subject_id text, name text, department text, difficulty text);
CREATE TABLE raw.sections     (_batch_id text NOT NULL, _row_num int NOT NULL,
    section_id text, subject_id text, term text, teacher_id text);
CREATE TABLE raw.enrolments   (_batch_id text NOT NULL, _row_num int NOT NULL,
    student_id text, section_id text);
CREATE TABLE raw.attendance   (_batch_id text NOT NULL, _row_num int NOT NULL,
    student_id text, section_id text, class_date text, present text);
CREATE TABLE raw.assessments  (_batch_id text NOT NULL, _row_num int NOT NULL,
    student_id text, section_id text, assessment_id text, week text, type text, score text, max_score text);
CREATE TABLE raw.assignments  (_batch_id text NOT NULL, _row_num int NOT NULL,
    assignment_id text, section_id text, due_at text, weight text);
CREATE TABLE raw.submissions  (_batch_id text NOT NULL, _row_num int NOT NULL,
    student_id text, assignment_id text, submitted_at text, grade text, status text);
CREATE TABLE raw.activity     (_batch_id text NOT NULL, _row_num int NOT NULL,
    student_id text, section_id text, activity_date text, clicks text, minutes text);
CREATE TABLE raw.outcomes     (_batch_id text NOT NULL, _row_num int NOT NULL,
    student_id text, section_id text, final_mark text, result text);
CREATE TABLE raw.demographics (_batch_id text NOT NULL, _row_num int NOT NULL,
    student_id text, gender text, age_band text, disability text, deprivation_band text, commuter text);

DO $$
DECLARE t text;
BEGIN
    FOR t IN SELECT table_name FROM information_schema.tables WHERE table_schema = 'raw' LOOP
        EXECUTE format('CREATE INDEX ON raw.%I (_batch_id)', t);
    END LOOP;
END $$;
