-- Phase 9: fairness tables and least-privilege grants. Idempotent: applied by `db-reset` and `db-migrate`.

-- ---------------------------------------------------------------------------
-- Fairness monitoring results (aggregates only: no individual demographics are stored here)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS ml.fairness_runs (
    run_id        text NOT NULL,           -- <model_version>:<term>:<scenario>@<UTC timestamp>
    model_version text NOT NULL,
    term          text NOT NULL,
    scenario      text NOT NULL,           -- e.g. 'monitor', 'bias-on', 'bias-on + mitigation'
    weeks         text NOT NULL,           -- weeks pooled, e.g. '6,8,10'
    group_attr    text NOT NULL,           -- gender, age_band, disability, deprivation_band, commuter
    "group"       text NOT NULL,
    metric        text NOT NULL,           -- n, n_students, flag_rate, recall, miss_rate, fpr, precision,
                                           -- mean_pred, observed_rate, calibration_gap
    value         double precision,
    n             integer NOT NULL,        -- rows (enrolment-weeks) in the group
    created_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, group_attr, "group", metric)
);
CREATE INDEX IF NOT EXISTS fairness_runs_latest ON ml.fairness_runs (model_version, term, scenario, created_at);

CREATE TABLE IF NOT EXISTS ml.fairness_alerts (
    run_id     text NOT NULL,
    group_attr text NOT NULL,
    metric     text NOT NULL,              -- recall_gap, fpr_gap, flag_rate_ratio, calibration_gap
    gap        double precision NOT NULL,
    threshold  double precision NOT NULL,
    detail     text NOT NULL,              -- which groups, in words
    PRIMARY KEY (run_id, group_attr, metric)
);

CREATE TABLE IF NOT EXISTS ml.proxy_audit (
    run_id     text NOT NULL,
    group_attr text NOT NULL,
    feature    text NOT NULL,              -- a model input, or '(all features)' for the joint measure
    metric     text NOT NULL,              -- mutual_info, abs_corr, joint_auc
    value      double precision NOT NULL,
    PRIMARY KEY (run_id, group_attr, feature, metric)
);

-- ---------------------------------------------------------------------------
-- Least privilege. The owner role (learnpulse_app) runs batch jobs (ETL, features, training).
--   learnpulse_api    serves the API and dashboard: reads predictions/features, writes feedback, actions and
--                     the access log. No access to restricted.* (demographics, ID map), raw.* or the answer key.
--   learnpulse_audit  runs fairness audits: reads restricted.demographics (not the ID map) and writes
--                     fairness results. No access to tokens, raw data or the answer key.
-- Roles are created by `db-init`; if a role does not exist yet its grants are skipped.
-- ---------------------------------------------------------------------------

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'learnpulse_api') THEN
        GRANT USAGE ON SCHEMA core, features, ml, audit TO learnpulse_api;
        GRANT SELECT ON ALL TABLES IN SCHEMA core, features, ml, audit TO learnpulse_api;
        REVOKE ALL ON ml.synthetic_truth FROM learnpulse_api;
        GRANT INSERT ON ml.feedback, ml.interventions, audit.access_log TO learnpulse_api;
        GRANT USAGE ON ALL SEQUENCES IN SCHEMA ml, audit TO learnpulse_api;
        ALTER DEFAULT PRIVILEGES IN SCHEMA core, features, ml, audit GRANT SELECT ON TABLES TO learnpulse_api;
        REVOKE ALL ON SCHEMA restricted, raw FROM learnpulse_api;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'learnpulse_audit') THEN
        GRANT USAGE ON SCHEMA core, features, ml, restricted TO learnpulse_audit;
        GRANT SELECT ON ALL TABLES IN SCHEMA core, features, ml TO learnpulse_audit;
        REVOKE ALL ON ml.synthetic_truth, core.api_tokens FROM learnpulse_audit;
        GRANT SELECT ON restricted.demographics TO learnpulse_audit;
        REVOKE ALL ON restricted.student_id_map FROM learnpulse_audit;
        GRANT INSERT ON ml.fairness_runs, ml.fairness_alerts, ml.proxy_audit TO learnpulse_audit;
        ALTER DEFAULT PRIVILEGES IN SCHEMA core, features, ml GRANT SELECT ON TABLES TO learnpulse_audit;
        REVOKE ALL ON SCHEMA raw, audit FROM learnpulse_audit;
    END IF;
END $$;
