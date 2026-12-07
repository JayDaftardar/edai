"""Response models. Wording follows the guide: "support priority" and "suggested check-in", never "at-risk"."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Priority = Literal["High", "Medium", "Low"]
Profile = Literal["Content struggle", "Time management", "Disengaging", "Sudden drop"]
Verdict = Literal["agree", "disagree", "already_aware", "not_relevant"]

PROBABILITY_DOC = ("Calibrated estimate (0-1) that this student will need academic support to pass this subject "
                   "(i.e. currently heading for Fail or Withdrawal). A prompt for a check-in, not a judgement.")


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    model_version: str | None


class Me(BaseModel):
    user_id: str
    name: str
    role: Literal["teacher", "advisor", "admin"]


class Term(BaseModel):
    term: str
    start_date: str
    weeks: int
    latest_week: int | None = Field(description="Latest week with predictions for the served model")


class SectionSummary(BaseModel):
    section_id: str
    subject_id: str
    subject_name: str
    term: str
    teacher_id: str
    teacher_name: str
    n_students: int
    week: int | None = Field(description="Week the priority counts refer to")
    n_high: int
    n_medium: int


class Reason(BaseModel):
    rank: int
    factor: str = Field(description="Reason group, e.g. attendance, lateness, score_level")
    reason: str = Field(description="Plain-language reason shown to teachers")
    feature: str
    value: float | None = Field(description="Value of `feature` this week")
    contribution: float = Field(description="Factor's SHAP contribution in log-odds; positive raises priority")


class StudentRow(BaseModel):
    student_key: str = Field(description="Pseudonymous student key")
    support_priority: Priority
    probability: float = Field(description=PROBABILITY_DOC)
    previous_priority: Priority | None = Field(description="Priority in the previous week")
    probability_change: float | None = Field(description="Change in probability since the previous week")
    top_reasons: list[str] = Field(description="Up to two 'why flagged' reasons")
    probability_trend: list[float | None] = Field(description="Probability for weeks 1..week (sparkline)")
    projected_mark: float | None
    mark_low: float | None = Field(description="10th percentile projected final mark")
    mark_high: float | None = Field(description="90th percentile projected final mark")
    attendance_4w: float | None
    latest_score: float | None
    late_submissions: int | None
    overdue_assignments: int | None
    profile: Profile | None = Field(description="Behaviour profile (High/Medium only); a hint, not a diagnosis")
    review_status: Verdict | None = Field(description="Latest teacher feedback up to this week; null = not reviewed")
    last_review_week: int | None
    actions_logged: int = Field(description="Interventions logged for this student in this section up to this week")


class SectionStudents(BaseModel):
    section_id: str
    subject_id: str
    subject_name: str
    term: str
    week: int
    model_version: str
    students: list[StudentRow] = Field(description="Sorted by probability, highest first")


class TimelinePoint(BaseModel):
    week: int
    attendance_4w: float | None
    attendance_term: float | None
    latest_score: float | None
    mean_score: float | None
    late_submissions: int | None
    overdue_assignments: int | None
    completion_rate: float | None
    clicks: float | None
    inactivity_days: float | None
    probability: float | None
    support_priority: Priority | None
    projected_mark: float | None
    mark_low: float | None
    mark_high: float | None
    section_median_attendance_4w: float | None
    section_p25_attendance_4w: float | None
    section_p75_attendance_4w: float | None
    section_median_latest_score: float | None
    section_p25_latest_score: float | None
    section_p75_latest_score: float | None
    section_median_clicks: float | None


class SectionTimeline(BaseModel):
    section_id: str
    subject_id: str
    subject_name: str
    term: str
    weeks: list[TimelinePoint]


class StudentTimeline(BaseModel):
    student_key: str
    model_version: str | None
    sections: list[SectionTimeline]


class SectionExplanation(BaseModel):
    section_id: str
    subject_id: str
    subject_name: str
    week: int
    support_priority: Priority
    probability: float = Field(description=PROBABILITY_DOC)
    projected_mark: float | None
    mark_low: float | None
    mark_high: float | None
    why_flagged: list[Reason]
    going_well: list[Reason]


class StudentExplanation(BaseModel):
    student_key: str
    model_version: str
    sections: list[SectionExplanation]


class TrendPoint(BaseModel):
    week: int
    n_students: int
    attendance_4w_p25: float | None
    attendance_4w_median: float | None
    attendance_4w_p75: float | None
    latest_score_p25: float | None
    latest_score_median: float | None
    latest_score_p75: float | None
    assessment_median_this_week: float | None = Field(description="Median score on this week's assessments")
    clicks_median: float | None
    late_share: float | None = Field(description="Late submissions ÷ assignments due, across the cohort")
    share_flagged: float | None = Field(description="Share of students with High or Medium priority")
    hard_week_alert: bool = Field(description="This week's assessment median is well below the subject's usual")


class SubjectTrends(BaseModel):
    subject_id: str
    subject_name: str
    term: str
    n_sections: int
    weeks: list[TrendPoint]


class ModelHealth(BaseModel):
    model_version: str | None
    trained_at: str | None
    test_metrics: dict | None = Field(description="Held-out test-term metrics recorded at training time")
    predictions_by_term: dict[str, dict[str, int]]
    explanations: int
    feedback_agreement: float | None = Field(
        None, description="(agree + already aware) / (agree + already aware + disagree), current model")
    feedback_count: int = 0


# --- Phase 8: recommendations, feedback, interventions -------------------------------------------------


class Suggestion(BaseModel):
    action: str = Field(description="Playbook action id (ml/playbook.yaml)")
    title: str
    description: str
    because: str = Field(description="Why this is suggested for this student")
    score: float


class SectionRecommendations(BaseModel):
    section_id: str
    subject_id: str
    subject_name: str
    week: int
    support_priority: Priority
    probability: float
    profile: Profile | None
    profile_confidence: float | None
    suggestions: list[Suggestion] = Field(description="Empty at Low priority")


class StudentRecommendations(BaseModel):
    student_key: str
    model_version: str
    sections: list[SectionRecommendations]


class FeedbackIn(BaseModel):
    student_key: str
    section_id: str
    week: int | None = Field(None, ge=1, le=52, description="Week of the prediction judged; default latest")
    verdict: Verdict
    note: str | None = Field(None, max_length=1000)


class FeedbackOut(BaseModel):
    feedback_id: int
    student_key: str
    section_id: str
    week: int
    model_version: str
    support_priority: Priority
    probability: float
    teacher_id: str
    verdict: Verdict
    note: str | None
    simulated: bool
    created_at: datetime


class InterventionIn(BaseModel):
    student_key: str
    section_id: str
    action: str = Field(description="Playbook action id, or 'other'")
    action_date: date | None = Field(None, description="Default: today")
    week: int | None = Field(None, ge=1, le=52, description="Term week this belongs to; default latest")
    note: str | None = Field(None, max_length=1000)


class InterventionOut(BaseModel):
    intervention_id: int
    student_key: str
    section_id: str
    week: int
    action: str
    action_title: str
    action_date: date
    teacher_id: str
    note: str | None
    simulated: bool
    created_at: datetime


class SectionHistory(BaseModel):
    section_id: str
    subject_id: str
    subject_name: str
    feedback: list[FeedbackOut]
    interventions: list[InterventionOut]


class StudentHistory(BaseModel):
    student_key: str
    sections: list[SectionHistory]


class FeedbackWeek(BaseModel):
    week: int
    n: int
    agree: int
    already_aware: int
    disagree: int
    not_relevant: int
    agreement: float | None


class DisagreeCase(BaseModel):
    student_key: str
    section_id: str
    week: int
    support_priority: Priority
    probability: float
    teacher_id: str
    note: str | None
    simulated: bool
    created_at: datetime


class FeedbackSummary(BaseModel):
    model_version: str | None
    term: str
    agreement: float | None
    n: int
    simulated_share: float | None
    by_week: list[FeedbackWeek]
    disagree_cases: list[DisagreeCase]


# --- Phase 9: fairness monitoring and access audit (admin) -------------------------------------------------


class FairnessGroup(BaseModel):
    group_attr: str
    group: str
    n_rows: int = Field(description="Enrolment-weeks pooled for this group")
    metrics: dict[str, float | None] = Field(
        description="flag_rate, recall, miss_rate, fpr, precision, mean_pred, observed_rate, calibration_gap, "
                    "n_enrol, and *_gap_vs_rest with *_gap_lo / *_gap_hi (family-wise 95% interval)")


class FairnessAlert(BaseModel):
    group_attr: str
    metric: str
    gap: float
    threshold: float
    detail: str


class ProxyValue(BaseModel):
    group_attr: str
    feature: str = Field(description="A model input, or '(all features)' for the joint measure")
    metric: str = Field(description="smd, abs_corr, mutual_info or joint_auc")
    value: float


class FairnessRunOut(BaseModel):
    run_id: str
    model_version: str
    term: str
    scenario: str
    weeks: str
    created_at: datetime
    groups: list[FairnessGroup]
    alerts: list[FairnessAlert]
    proxy: list[ProxyValue]


class FairnessLatest(BaseModel):
    runs: list[FairnessRunOut] = Field(description="Newest run per model version, term and scenario")


class AccessEntry(BaseModel):
    log_id: int
    at: datetime
    user_id: str
    role: str
    method: str
    path: str
    section_id: str | None
    student_key: str | None
    n_students: int | None
    status: int


class AccessSummaryRow(BaseModel):
    user_id: str
    name: str | None
    role: str
    reads: int
    students: int = Field(description="Distinct students read individually")
    sections: int
    last_at: datetime


class AccessDay(BaseModel):
    day: date
    reads: int


class AccessLog(BaseModel):
    days: int
    summary: list[AccessSummaryRow]
    by_day: list[AccessDay]
    entries: list[AccessEntry] = Field(description="Newest first")


# --- Phase 10: intervention effectiveness and study suggestions ------------------------------------------------


class EffectivenessRow(BaseModel):
    action: str = Field(description="Playbook action id, or 'any'")
    action_title: str
    profile: str = Field(description="'All', a behaviour profile, or 'Not flagged'")
    outcome: Literal["final_mark", "fail_or_withdraw_pct", "risk_change"]
    n_treated: int
    n_pairs: int = Field(description="Matched pairs the comparison rests on")
    estimate: float = Field(description="Acted-on students minus matched similar students")
    ci_low: float
    ci_high: float


class Effectiveness(BaseModel):
    term: str
    model_version: str
    run_at: datetime
    profile: str | None = Field(description="Profile requested (rows also include 'All')")
    evidence_quality: Literal["low"] = Field(
        description="Always 'low': an observational comparison, not an experiment")
    caveat: str
    how_to_read: str
    rows: list[EffectivenessRow]


class StudyResource(BaseModel):
    kind: str
    title: str
    note: str | None = None


class WeakTopic(BaseModel):
    topic: str
    student_mean: float = Field(description="Student's mean quiz mark on this topic (0-1)")
    class_mean: float = Field(description="Their section's mean on the same topic (0-1)")
    n_quizzes: int
    gap: float = Field(description="Shrunk difference from the student's own average; negative = weaker")
    resources: list[StudyResource]


class SectionStudy(BaseModel):
    section_id: str
    subject_id: str
    subject_name: str
    week: int
    topics_available: bool = Field(description="False when this subject's quizzes are not tagged with topics")
    weak_topics: list[WeakTopic]
    strongest_topic: str | None
    note: str


class StudentStudy(BaseModel):
    student_key: str
    sections: list[SectionStudy]
