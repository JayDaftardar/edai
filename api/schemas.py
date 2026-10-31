"""Response models. Wording follows the guide: "support priority" and "suggested check-in", never "at-risk"."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Priority = Literal["High", "Medium", "Low"]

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
    feedback_agreement: float | None = Field(None, description="Teacher agreement rate (Phase 8)")
