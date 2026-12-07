-- Phase 10: enhancements. Idempotent: applied by `db-reset` and `db-migrate`.
--   * quiz topics (personalised study suggestions)
--   * landing tables for the optional interventions / topics files of a batch
--   * synthetic answer keys for intervention effects and topic strengths (evaluation only)
--   * intervention-effectiveness results (matched comparisons, associational)

-- Which topic a quiz covers, per subject (quiz ids are shared across sections of a subject).
CREATE TABLE IF NOT EXISTS core.assessment_topics (
    subject_id    text NOT NULL REFERENCES core.subjects,
    assessment_id text NOT NULL,
    topic         text NOT NULL,
    PRIMARY KEY (subject_id, assessment_id)
);

CREATE TABLE IF NOT EXISTS raw.interventions (_batch_id text NOT NULL, _row_num int NOT NULL,
    student_id text, section_id text, week text, action text, action_date text, teacher_id text);
CREATE TABLE IF NOT EXISTS raw.assessment_topics (_batch_id text NOT NULL, _row_num int NOT NULL,
    subject_id text, assessment_id text, topic text);
CREATE INDEX IF NOT EXISTS raw_interventions_batch ON raw.interventions (_batch_id);
CREATE INDEX IF NOT EXISTS raw_assessment_topics_batch ON raw.assessment_topics (_batch_id);

-- Answer keys (synthetic only; never read by serving code, like ml.synthetic_truth).
CREATE TABLE IF NOT EXISTS ml.intervention_truth (
    student_key        text NOT NULL,
    section_id         text NOT NULL,
    action             text NOT NULL,
    week               smallint NOT NULL,
    hidden_cause       text NOT NULL,
    true_effect_mark   real,               -- final mark with the action minus without it (NULL if withdrawn)
    true_effect_atrisk real,               -- change in P(Fail or Withdrawn): -1, 0 or +1 for this enrolment
    PRIMARY KEY (student_key, section_id),
    FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments
);
CREATE TABLE IF NOT EXISTS ml.topic_truth (
    student_key text NOT NULL,
    section_id  text NOT NULL,
    topic       text NOT NULL,
    topic_aff   real NOT NULL,             -- hidden strength on this topic (negative = weaker)
    PRIMARY KEY (student_key, section_id, topic),
    FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments
);

-- Matched comparisons of students who received an action with similar students who did not. Associational.
CREATE TABLE IF NOT EXISTS ml.intervention_effects (
    run_id        text NOT NULL,           -- <term>@<UTC timestamp>
    term          text NOT NULL,
    model_version text NOT NULL,
    action        text NOT NULL,           -- playbook action id, or 'any'
    profile       text NOT NULL,           -- behaviour profile at the time, 'All', or 'Not flagged'
    outcome       text NOT NULL,           -- final_mark, at_risk_pct, risk_change
    n_treated     integer NOT NULL,
    n_pairs       integer NOT NULL,
    estimate      double precision,        -- treated minus matched comparison
    ci_low        double precision,
    ci_high       double precision,
    created_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, action, profile, outcome)
);

-- Serving code may read effectiveness and topics, never the answer keys (default privileges from migration 003
-- already grant SELECT on new tables, so the keys are revoked explicitly).
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'learnpulse_api') THEN
        REVOKE ALL ON ml.intervention_truth, ml.topic_truth FROM learnpulse_api;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'learnpulse_audit') THEN
        REVOKE ALL ON ml.intervention_truth, ml.topic_truth FROM learnpulse_audit;
    END IF;
END $$;
