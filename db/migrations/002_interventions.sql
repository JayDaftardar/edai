-- Phase 8: risk profiles, teacher feedback, interventions. Idempotent.

-- Behaviour profile of a flagged prediction (High/Medium), from ml/cluster_profiles.py. Derived data:
-- deleted with its prediction.
CREATE TABLE IF NOT EXISTS ml.profiles (
    prediction_id bigint PRIMARY KEY REFERENCES ml.predictions ON DELETE CASCADE,
    profile       text NOT NULL,
    confidence    real NOT NULL CHECK (confidence BETWEEN 0 AND 1)
);

-- Teacher judgement on a prediction. Kept when predictions are recomputed: the student/section/week and
-- what was shown are stored here, and the link to the prediction is cleared rather than cascaded.
CREATE TABLE IF NOT EXISTS ml.feedback (
    feedback_id      bigserial PRIMARY KEY,
    student_key      text NOT NULL,
    section_id       text NOT NULL,
    week             smallint NOT NULL,
    model_version    text NOT NULL,
    prediction_id    bigint REFERENCES ml.predictions ON DELETE SET NULL,
    support_priority text NOT NULL,            -- what the teacher was shown
    probability      real NOT NULL,
    teacher_id       text NOT NULL REFERENCES core.teachers,
    verdict          text NOT NULL CHECK (verdict IN ('agree', 'disagree', 'already_aware', 'not_relevant')),
    note             text,
    simulated        boolean NOT NULL DEFAULT false,
    created_at       timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments
);
CREATE INDEX IF NOT EXISTS feedback_student ON ml.feedback (student_key, section_id, week);
CREATE INDEX IF NOT EXISTS feedback_week ON ml.feedback (model_version, week);

-- Actions teachers took (or planned). `action` is a playbook action id, or 'other'.
CREATE TABLE IF NOT EXISTS ml.interventions (
    intervention_id bigserial PRIMARY KEY,
    student_key     text NOT NULL,
    section_id      text NOT NULL,
    week            smallint NOT NULL,         -- term week the action was logged in
    action          text NOT NULL,
    action_date     date NOT NULL,
    teacher_id      text NOT NULL REFERENCES core.teachers,
    note            text,
    simulated       boolean NOT NULL DEFAULT false,
    created_at      timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (student_key, section_id) REFERENCES core.enrolments
);
CREATE INDEX IF NOT EXISTS interventions_student ON ml.interventions (student_key, section_id, week);
