-- Phase 6: API authentication and access audit. Idempotent: applied by `db-reset` and `db-migrate`.

-- Demo API tokens. Only a SHA-256 hash is stored; the token itself is shown once when issued.
CREATE TABLE IF NOT EXISTS core.api_tokens (
    token_hash text PRIMARY KEY,
    teacher_id text NOT NULL REFERENCES core.teachers,
    label      text,
    created_at timestamptz NOT NULL DEFAULT now(),
    revoked_at timestamptz
);

-- Every student-level read through the API (who looked at what, when).
CREATE TABLE IF NOT EXISTS audit.access_log (
    log_id      bigserial PRIMARY KEY,
    at          timestamptz NOT NULL DEFAULT now(),
    user_id     text NOT NULL,
    role        text NOT NULL,
    method      text NOT NULL,
    path        text NOT NULL,
    section_id  text,
    student_key text,
    n_students  integer,                    -- size of a list read (e.g. a section's priority list)
    status      smallint NOT NULL
);
CREATE INDEX IF NOT EXISTS access_log_user_at ON audit.access_log (user_id, at);
CREATE INDEX IF NOT EXISTS access_log_student ON audit.access_log (student_key);

-- Fast lookup of the model version currently being served.
CREATE INDEX IF NOT EXISTS predictions_created_at ON ml.predictions (created_at);
