"""Simulated teacher feedback and logged actions, for synthetic demos (rows marked `simulated = true`).

Each fortnight teachers review some of their High/Medium students. They agree more often when the student
really does end up at risk (synthetic labels), and disagree more often when not. After agreeing, they
sometimes log the playbook's top suggestion as an action. Re-running replaces earlier simulated rows for the
same terms; real feedback is never touched.

Usage:
    python -m ml.simulate_feedback                       # test and newest terms
    python -m ml.simulate_feedback --terms 2028-T1 --seed 3
"""

from __future__ import annotations

import argparse
from datetime import timedelta

import numpy as np
import pandas as pd
import psycopg

from config import settings
from etl.load_synthetic import copy_frame
from features.build_features import query_df
from ml import playbook
from ml.predict import latest_version
from ml.terms import load_terms

REVIEW_WEEKS = [4, 6, 8, 10, 12]
REVIEW_RATE = 0.6          # share of flagged students reviewed in a review week
ACTION_RATE = 0.6          # share of agreeing reviews that log an action
VERDICTS = ["agree", "already_aware", "disagree", "not_relevant"]
P_VERDICT = {True: [0.70, 0.20, 0.07, 0.03],   # student really ends at risk
             False: [0.30, 0.10, 0.50, 0.10]}  # student ends fine: more disagreement
NOTES = {
    "agree": ["Will check in after class.", "Agree; marks have dropped.", "Noticed this too.", None, None],
    "already_aware": ["Already talking with the student.", "Known; plan in place.", None],
    "disagree": ["Student is doing fine in class.", "One bad quiz; not a pattern.", "Absences were authorised.",
                 None],
    "not_relevant": ["Student has left this section.", None],
}


def simulate(conn, terms: list[str], version: str, seed: int = 0) -> tuple[int, int]:
    rng = np.random.default_rng(seed)
    rows = query_df(conn, """
        SELECT p.prediction_id, p.student_key, p.section_id, p.term, p.week, p.prob, p.band, s.teacher_id,
               t.start_date, l.at_risk, pr.profile, pr.confidence,
               (SELECT json_agg(json_build_array(e.factor, e.rank, e.reason) ORDER BY e.rank)
                FROM ml.explanations e WHERE e.prediction_id = p.prediction_id AND e.direction = 'risk') AS reasons
        FROM ml.predictions p
        JOIN core.sections s USING (section_id)
        JOIN core.terms t ON t.term = p.term
        JOIN features.labels l USING (student_key, section_id)
        LEFT JOIN ml.profiles pr USING (prediction_id)
        WHERE p.model_version = %s AND p.term = ANY(%s) AND p.week = ANY(%s) AND p.band <> 'Low'
        ORDER BY p.term, p.section_id, p.student_key, p.week""", [version, terms, REVIEW_WEEKS])
    rows = rows[rng.random(len(rows)) < REVIEW_RATE].reset_index(drop=True)
    verdict = [rng.choice(VERDICTS, p=P_VERDICT[bool(r)]) for r in rows["at_risk"]]
    note = [rng.choice(np.array(NOTES[v], dtype=object)) for v in verdict]
    fb = pd.DataFrame({
        "student_key": rows["student_key"], "section_id": rows["section_id"], "week": rows["week"],
        "model_version": version, "prediction_id": rows["prediction_id"], "support_priority": rows["band"],
        "probability": rows["prob"], "teacher_id": rows["teacher_id"], "verdict": verdict, "note": note,
        "simulated": True})

    acts = []
    for i in np.where(np.isin(verdict, ["agree", "already_aware"]) & (rng.random(len(rows)) < ACTION_RATE))[0]:
        r = rows.loc[i]
        reasons = [playbook.Reason(f, int(k), txt) for f, k, txt in (r["reasons"] or [])]
        top = playbook.recommend(reasons, r["profile"], r["band"],
                                 r["confidence"] if pd.notna(r["confidence"]) else 1.0)[0]
        acts.append({"student_key": r["student_key"], "section_id": r["section_id"], "week": r["week"],
                     "action": top["action"],
                     "action_date": pd.Timestamp(r["start_date"]) + timedelta(days=7 * (int(r["week"]) - 1) + 4),
                     "teacher_id": r["teacher_id"], "note": None, "simulated": True})
    acts = pd.DataFrame(acts)
    if len(acts):
        acts["action_date"] = acts["action_date"].dt.strftime("%Y-%m-%d")

    scope = "simulated AND section_id IN (SELECT section_id FROM core.sections WHERE term = ANY(%s))"
    conn.execute(f"DELETE FROM ml.feedback WHERE {scope}", [terms])
    conn.execute(f"DELETE FROM ml.interventions WHERE {scope}", [terms])
    copy_frame(conn, "ml.feedback", fb)
    if len(acts):
        copy_frame(conn, "ml.interventions", acts)
    return len(fb), len(acts)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--terms", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = load_terms()
    terms = a.terms or [cfg["test"]["term"], cfg["robustness"]["term"]]
    with psycopg.connect(settings.conninfo()) as conn:
        n_fb, n_act = simulate(conn, terms, latest_version(), a.seed)
        conn.commit()
    print(f"simulated {n_fb:,} feedback rows and {n_act:,} logged actions for {terms}")


if __name__ == "__main__":
    main()
