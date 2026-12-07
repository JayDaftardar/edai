"""Personalised study suggestions: which quiz topics is a student weakest on, and what could help?

For one section, each quiz is tagged with a topic (core.assessment_topics). A student's weak topics are those
where their quiz marks are low *relative to their own other topics* and below the class on that topic, with
shrinkage because a topic has only a few quizzes. Suggestions are for the teacher to review and share: the
teacher stays the gatekeeper (the dashboard drafts a message but sends nothing, and students never see priorities).

Only quizzes up to the chosen week are used, so replaying an earlier week shows what was known then.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

RESOURCES_FILE = Path(__file__).with_name("resources.yaml")
MIN_QUIZZES = 2        # quizzes on a topic before it can be called weak
MIN_GAP = 0.04         # shrunk deficit (fraction of a quiz mark) below the student's own average
TOP_WEAK = 2
GENERIC = [{"kind": "support", "title": "Ask your teacher for practice questions on this topic",
            "note": "no catalogued resources for this topic yet"}]
_cache: dict = {}


@dataclass(frozen=True)
class TopicResult:
    topic: str
    student_mean: float
    class_mean: float
    n_quizzes: int
    gap: float            # shrunk (topic mean - own overall mean); negative = weaker than their other topics


def _catalogue() -> dict:
    mtime = RESOURCES_FILE.stat().st_mtime if RESOURCES_FILE.exists() else 0
    if _cache.get("mtime") != mtime:
        _cache.update(mtime=mtime, data=yaml.safe_load(RESOURCES_FILE.read_text(encoding="utf-8")) or {}
                      if mtime else {})
    return _cache["data"]


def resources_for(subject_id: str, topic: str) -> list[dict]:
    return _catalogue().get(subject_id, {}).get(topic) or GENERIC


def topic_table(quizzes: pd.DataFrame, student_key: str) -> list[TopicResult]:
    """Per-topic summary for one student. `quizzes`: every student's quizzes in the section up to the week, with
    columns student_key, topic, pct (score / max score, 0-1)."""
    mine = quizzes[quizzes["student_key"] == student_key]
    if mine.empty:
        return []
    overall = mine["pct"].mean()
    klass = quizzes.groupby("topic")["pct"].mean()
    out = []
    for topic, g in mine.groupby("topic"):
        n = len(g)
        out.append(TopicResult(topic, float(g["pct"].mean()), float(klass[topic]), n,
                               float((g["pct"].mean() - overall) * n / (n + 1))))
    return out


def weak_topics(results: list[TopicResult], top: int = TOP_WEAK) -> list[TopicResult]:
    weak = [r for r in results if r.n_quizzes >= MIN_QUIZZES and r.gap <= -MIN_GAP and r.student_mean < r.class_mean]
    return sorted(weak, key=lambda r: r.gap)[:top]


def strongest_topic(results: list[TopicResult]) -> TopicResult | None:
    ok = [r for r in results if r.n_quizzes >= MIN_QUIZZES and r.gap > MIN_GAP]
    return max(ok, key=lambda r: r.gap) if ok else None
