-- Weekly per-enrolment aggregates for the feature pipeline (read by features/build_features.py).
--
-- One row per (student, section, term week). Each `*_wk` column uses only records dated inside
-- that week; the cumulative (`*_cum`) and rolling 4-week (`*_4w`) columns are window functions
-- over weeks <= the row's week. So every value is known by the end of the row's week (no leakage).
--
-- Parameter: %(terms)s  text[] of term ids to build.

WITH grid AS (
    SELECT e.student_key, e.section_id, s.subject_id, s.term, t.start_date, w.week
    FROM core.enrolments e
    JOIN core.sections s USING (section_id)
    JOIN core.terms t USING (term)
    CROSS JOIN LATERAL generate_series(1, t.weeks) AS w(week)
    WHERE s.term = ANY(%(terms)s)
),
att AS (
    SELECT a.student_key, a.section_id, (a.class_date - t.start_date) / 7 + 1 AS week,
           count(*)                           AS rows_wk,
           count(a.present)                   AS recorded_wk,
           count(*) FILTER (WHERE a.present)  AS attended_wk
    FROM core.attendance a
    JOIN core.sections s USING (section_id)
    JOIN core.terms t USING (term)
    WHERE s.term = ANY(%(terms)s)
    GROUP BY 1, 2, 3
),
held AS (   -- classes that took place: any register entry for the section on that date
    SELECT a.section_id, (a.class_date - t.start_date) / 7 + 1 AS week, count(DISTINCT a.class_date) AS held_wk
    FROM core.attendance a
    JOIN core.sections s USING (section_id)
    JOIN core.terms t USING (term)
    WHERE s.term = ANY(%(terms)s)
    GROUP BY 1, 2
),
act AS (
    SELECT a.student_key, a.section_id, (a.activity_date - t.start_date) / 7 + 1 AS week,
           sum(a.clicks) AS clicks_wk, sum(a.minutes) AS minutes_wk, count(*) AS active_days_wk,
           max(a.activity_date) AS last_active_wk
    FROM core.activity a
    JOIN core.sections s USING (section_id)
    JOIN core.terms t USING (term)
    WHERE s.term = ANY(%(terms)s)
    GROUP BY 1, 2, 3
),
asm AS (
    SELECT a.student_key, a.section_id, a.week,
           count(*)                          AS taken_wk,
           count(a.score)                    AS scored_wk,
           sum(a.score / a.max_score)        AS pct_sum_wk
    FROM core.assessments a
    JOIN core.sections s USING (section_id)
    WHERE s.term = ANY(%(terms)s)
    GROUP BY 1, 2, 3
),
asm_held AS (   -- assessments that took place in the section (someone sat them)
    SELECT a.section_id, a.week, count(DISTINCT a.assessment_id) AS assessments_held_wk
    FROM core.assessments a
    JOIN core.sections s USING (section_id)
    WHERE s.term = ANY(%(terms)s)
    GROUP BY 1, 2
),
weekly AS (
    SELECT g.student_key, g.section_id, g.subject_id, g.term, g.start_date, g.week,
           coalesce(h.held_wk, 0)              AS held_wk,
           coalesce(at.recorded_wk, 0)         AS recorded_wk,
           coalesce(at.attended_wk, 0)         AS attended_wk,
           coalesce(ac.clicks_wk, 0)           AS clicks_wk,
           coalesce(ac.minutes_wk, 0)          AS minutes_wk,
           coalesce(ac.active_days_wk, 0)      AS active_days_wk,
           ac.last_active_wk,
           coalesce(ah.assessments_held_wk, 0) AS assessments_held_wk,
           coalesce(sm.taken_wk, 0)            AS taken_wk,
           coalesce(sm.scored_wk, 0)           AS scored_wk,
           coalesce(sm.pct_sum_wk, 0)          AS pct_sum_wk
    FROM grid g
    LEFT JOIN held h      ON h.section_id = g.section_id AND h.week = g.week
    LEFT JOIN att at      ON at.student_key = g.student_key AND at.section_id = g.section_id AND at.week = g.week
    LEFT JOIN act ac      ON ac.student_key = g.student_key AND ac.section_id = g.section_id AND ac.week = g.week
    LEFT JOIN asm_held ah ON ah.section_id = g.section_id AND ah.week = g.week
    LEFT JOIN asm sm      ON sm.student_key = g.student_key AND sm.section_id = g.section_id AND sm.week = g.week
)
SELECT w.*,
       sum(held_wk)             OVER cum AS held_cum,
       sum(recorded_wk)         OVER cum AS recorded_cum,
       sum(attended_wk)         OVER cum AS attended_cum,
       sum(recorded_wk)         OVER r4  AS recorded_4w,
       sum(attended_wk)         OVER r4  AS attended_4w,
       sum(clicks_wk)           OVER r4  AS clicks_4w,
       max(last_active_wk)      OVER cum AS last_active,
       sum(assessments_held_wk) OVER cum AS assessments_held_cum,
       sum(taken_wk)            OVER cum AS taken_cum,
       sum(scored_wk)           OVER cum AS scored_cum,
       sum(pct_sum_wk)          OVER cum AS pct_sum_cum,
       sum(scored_wk)           OVER r4  AS scored_4w,
       sum(pct_sum_wk)          OVER r4  AS pct_sum_4w
FROM weekly w
WINDOW cum AS (PARTITION BY student_key, section_id ORDER BY week ROWS UNBOUNDED PRECEDING),
       r4  AS (PARTITION BY student_key, section_id ORDER BY week ROWS 3 PRECEDING)
ORDER BY term, student_key, section_id, week;
