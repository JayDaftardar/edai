"""Synthetic college generator for LearnPulse.

Simulates one 16-week term: students with hidden traits (ability, engagement, organisation,
per-subject affinity, optional shocks) and an archetype, from which the four observable
indicators (attendance, assessments, assignment submissions, LMS activity) and the final
outcome are drawn. The hidden causes are written to `synthetic_truth.csv` as an answer key.

Usage:
    python -m etl.generate_synthetic --seed 42
    python -m etl.generate_synthetic --seed 7 --term 2027-T1 --bias on --archetype-mix shock=0.10
    python -m etl.generate_synthetic --seed 55 --term 2032-T1 --interventions on --topics on   # Phase 10

See docs/synthetic_data.md for the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from config import ROOT

# ---------------------------------------------------------------------------
# Design constants
# ---------------------------------------------------------------------------

WEEKS = 16
QUIZ_WEEKS = [2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14]
MIDTERM_WEEK, FINAL_WEEK = 8, 16
ASSIGNMENT_WEEKS = [3, 6, 10, 14]
QUIZ_MAX, MIDTERM_MAX, FINAL_MAX = 20, 50, 100
# Final mark weights; each assignment carries ASSIGNMENT_SHARE / len(ASSIGNMENT_WEEKS).
QUIZ_SHARE, ASSIGNMENT_SHARE, MIDTERM_SHARE, FINAL_SHARE = 0.10, 0.30, 0.20, 0.40
PASS_MARK, DISTINCTION_MARK = 40, 70
UTC_OFFSET = "+05:30"

# Withdrawal: weekly engagement below this for 3 consecutive weeks, collapse completed by week 14.
COLLAPSE_LEVEL, WITHDRAW_LAST_WEEK = -1.5, 14

ARCHETYPES = ["steady", "high", "content", "time", "disengage", "shock"]
DEFAULT_MIX = {"steady": 0.55, "high": 0.15, "content": 0.10, "time": 0.08, "disengage": 0.07, "shock": 0.05}
CAUSES = {
    "content": "content",
    "time": "time_management",
    "disengage": "disengagement",
    "shock": "shock",
}

# Trait distributions per archetype: (mean, sd).
ABILITY = {"steady": (0.0, 0.6), "high": (1.1, 0.4), "content": (-0.5, 0.5),
           "time": (0.0, 0.6), "disengage": (-0.1, 0.6), "shock": (0.1, 0.6)}
ENGAGEMENT = {"steady": (0.6, 0.45), "high": (1.1, 0.35), "content": (0.6, 0.45),
              "time": (0.5, 0.4), "disengage": (0.4, 0.45), "shock": (0.6, 0.4)}
ORGANISATION = {"steady": (0.3, 0.6), "high": (1.0, 0.4), "content": (0.3, 0.6),
                "time": (-0.8, 0.4), "disengage": (0.0, 0.6), "shock": (0.3, 0.6)}
ONSET = {"content": (3, 7), "time": (3, 7), "disengage": (3, 8), "shock": (5, 12)}

# (subject_id, name, department, difficulty)
SUBJECTS = [
    ("MATH101", "Calculus I", "Science", 0.6),
    ("PHYS101", "Physics I", "Science", 0.5),
    ("CHEM101", "General Chemistry", "Science", 0.3),
    ("CS101", "Programming Fundamentals", "Computing", 0.4),
    ("CS102", "Data Structures", "Computing", 0.7),
    ("CS103", "Databases", "Computing", 0.2),
    ("BUS101", "Financial Accounting", "Business", 0.3),
    ("BUS102", "Microeconomics", "Business", 0.4),
    ("BUS103", "Marketing Principles", "Business", -0.2),
    ("HUM101", "Academic Writing", "Humanities", -0.1),
    ("HUM102", "Modern History", "Humanities", 0.0),
    ("HUM103", "Introduction to Psychology", "Humanities", 0.1),
]
DEPARTMENTS = ["Science", "Computing", "Business", "Humanities"]
PROGRAMMES = {"Science": "BSc Physical Sciences", "Computing": "BSc Computer Science",
              "Business": "BBA Business Administration", "Humanities": "BA Liberal Arts"}
SECTION_SIZE = 55
# Cohort-wide "hard week" per subject: a quiz week where everyone's skill drops.
HARD_WEEK_CANDIDATES = [5, 6, 7, 9, 10, 11, 12, 13]
HARD_WEEK_BUMP = 0.9

# Timetable slots: (weekday offset from Monday, hour, attendance logit effect).
SLOTS = [(0, 9, 0.0), (0, 14, 0.0), (1, 8, -0.3), (1, 11, 0.1), (2, 10, 0.1),
         (2, 15, 0.0), (3, 9, 0.0), (3, 16, -0.15), (4, 9, -0.2), (4, 15, -0.4)]
DAY_WEIGHTS = [0.18, 0.17, 0.17, 0.16, 0.12, 0.08, 0.12]  # LMS activity by weekday, Mon..Sun

# --bias on: commuters lose attendance only (not ability), so a model leaning on attendance
# over-flags them. Used by the Phase 9 proof test.
COMMUTER_ATTENDANCE_PENALTY = 0.7

# --- Phase 10 (both off by default, so existing seeds give byte-identical data) ------------------------------------
# Teachers review their classes in these weeks and act on the students who look most in need. The choice depends
# on what a teacher could see (marks, engagement), so who gets help is confounded with who needs it.
REVIEW_WEEKS = [5, 7, 9]
REVIEW_SHARE = 0.06            # share of still-untreated enrolments acted on in each review week
ACTIONS = ["tutoring", "deadline_planning", "personal_checkin", "wellbeing_checkin"]  # playbook ids
P_MATCHED_ACTION = 0.75        # chance a teacher picks the action that fits the hidden cause; else a random one
RAMP_WEEKS = 2                 # an action works fully this many weeks after it happens
# Planted effects (on the latent state, from the week after the action; scaled by Params.intervention_effect)
EFFECT = {"tutoring_skill": (0.55, 0.15),         # skill gain (content-struggle students, other students)
          "deadline_drift_cut": 0.70,             # share of time-management drift removed (time-mgmt students)
          "deadline_organisation": 0.60,          # organisation gain for any student
          "checkin_engagement": (0.50, 0.30),     # engagement gain (gradual disengagers, other students)
          "wellbeing_engagement": (0.80, 0.15)}   # engagement gain (while a shock is active, otherwise)
N_TOPICS, TOPIC_SD = 5, 0.45   # quizzes cycle through 5 topics per subject; students differ by topic
SUBJECT_TOPICS = {
    "MATH101": ["Limits", "Differentiation", "Applications of derivatives", "Integration", "Sequences and series"],
    "PHYS101": ["Kinematics", "Forces and Newton's laws", "Energy and work", "Momentum and collisions", "Oscillations"],
    "CHEM101": ["Atomic structure", "Chemical bonding", "Stoichiometry", "Thermochemistry", "Equilibrium"],
    "CS101": ["Variables and control flow", "Functions", "Arrays and strings", "Recursion", "Debugging and testing"],
    "CS102": ["Linked lists", "Stacks and queues", "Trees", "Hash tables", "Sorting and complexity"],
    "CS103": ["Relational modelling", "SQL queries", "Normalisation", "Transactions", "Indexing"],
    "BUS101": ["The accounting equation", "Double-entry bookkeeping", "Financial statements", "Depreciation",
               "Ratio analysis"],
    "BUS102": ["Demand and supply", "Elasticity", "Costs and production", "Market structures", "Market failure"],
    "BUS103": ["Market segmentation", "Consumer behaviour", "Branding", "Pricing", "Promotion strategy"],
    "HUM101": ["Thesis statements", "Structuring arguments", "Using evidence", "Citation and referencing",
               "Editing and style"],
    "HUM102": ["The industrial revolution", "Nationalism", "The First World War", "The interwar period",
               "Decolonisation"],
    "HUM103": ["Research methods", "Memory", "Learning and behaviour", "Human development", "Social psychology"],
}

FIRST_NAMES = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Meera", "Arjun", "Kavya", "Sameer",
               "Neha", "David", "Sarah", "Omar", "Fatima", "Lucas", "Emma", "Kenji", "Aisha"]
LAST_NAMES = ["Sharma", "Patel", "Iyer", "Deshmukh", "Kulkarni", "Reddy", "Nair", "Joshi",
              "Fernandes", "Khan", "Smith", "Garcia", "Okafor", "Tanaka", "Muller", "Rossi"]


@dataclass
class Params:
    students: int = 1500
    seed: int = 42
    bias: bool = False
    archetype_mix: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MIX))
    shock_rate: float = 0.03  # background shocks among steady / high-performing students
    mess: bool = True
    noise: float = 1.0  # multiplier on observation noise
    term: str = "2026-T1"
    start_date: date = date(2026, 9, 7)  # a Monday
    interventions: bool = False       # teachers act on students who look in need, with planted effects
    intervention_effect: float = 1.0  # 0 = the same actions with no effect: the exact counterfactual world
    topics: bool = False              # tag quizzes with topics and give students topic strengths
    obs_replicate: int = 0            # interventions mode: which observation-noise stream (same students)
    truth_replicates: int = 10        # replicate worlds averaged to get the expected true effects

    def run_id(self) -> str:
        rid = f"{self.term}_seed{self.seed}_bias-{'on' if self.bias else 'off'}"
        defaults = Params(seed=self.seed, bias=self.bias, term=self.term, start_date=self.start_date)
        if self != defaults:  # other knobs changed: add a short fingerprint so runs don't collide
            rid += "_" + hashlib.sha1(json.dumps(asdict(self), default=str).encode()).hexdigest()[:6]
        return rid


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def allocate(n: int, probs: np.ndarray) -> np.ndarray:
    """Exact counts per category summing to n (largest-remainder rounding)."""
    raw = probs * n
    counts = np.floor(raw).astype(int)
    counts[np.argsort(-(raw - counts))[: n - counts.sum()]] += 1
    return counts


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate(p: Params) -> dict[str, pd.DataFrame]:
    """Return clean tables keyed by CSV name (no mess injected)."""
    rng = np.random.default_rng(p.seed)
    W, tt = WEEKS, np.arange(1, WEEKS + 1)
    n = p.students
    A = {a: i for i, a in enumerate(ARCHETYPES)}
    subj_diff = np.array([s[3] for s in SUBJECTS])
    n_subj = len(SUBJECTS)

    # --- students: archetype and hidden traits ---------------------------------
    probs = np.array([p.archetype_mix.get(a, 0.0) for a in ARCHETYPES], dtype=float)
    probs /= probs.sum()
    arch = rng.permutation(np.repeat(np.arange(len(ARCHETYPES)), allocate(n, probs)))

    def trait(spec):
        mu = np.array([spec[a][0] for a in ARCHETYPES])[arch]
        sd = np.array([spec[a][1] for a in ARCHETYPES])[arch]
        return rng.normal(mu, sd)

    ability, eng0, org = trait(ABILITY), trait(ENGAGEMENT), trait(ORGANISATION)
    eng0 += 0.25 * (ability - ability.mean())  # able students tend to be a little more engaged
    att_habit = rng.normal(0, 0.5, n)    # attendance habit independent of outcomes
    lms_habit = rng.normal(0, 0.4, n)    # LMS usage habit
    exam_trait = rng.normal(0, 0.3, n)   # exam performance vs coursework

    onset = np.full(n, np.nan)
    for a, (lo, hi) in ONSET.items():
        m = arch == A[a]
        onset[m] = rng.integers(lo, hi + 1, m.sum())
    decline = np.where(arch == A["disengage"], rng.uniform(0.15, 0.30, n), 0.0)

    shock_week, shock_sev = np.full(n, np.inf), np.zeros(n)
    m = arch == A["shock"]
    shock_week[m], shock_sev[m] = onset[m], rng.uniform(1.6, 3.0, m.sum())
    background = np.isin(arch, [A["steady"], A["high"]]) & (rng.random(n) < p.shock_rate)
    shock_week[background] = rng.integers(4, 14, background.sum())
    shock_sev[background] = rng.uniform(0.8, 1.6, background.sum())
    onset[background] = shock_week[background]

    # Weekly engagement: eng(i,t) = engagement - decline*t' - shock*[t >= shock_week] + AR(1) noise
    since = np.clip(tt[None, :] - np.nan_to_num(onset, nan=99)[:, None], 0, None)
    eps = rng.normal(0, 0.2 * p.noise, (n, W))
    ar = np.zeros((n, W))
    for w in range(W):
        ar[:, w] = (0.6 * ar[:, w - 1] if w else 0) + eps[:, w]
    eng = (eng0[:, None] - decline[:, None] * since
           - shock_sev[:, None] * (tt[None, :] >= shock_week[:, None]) + ar)

    low = eng < COLLAPSE_LEVEL
    run3 = low[:, :-2] & low[:, 1:-1] & low[:, 2:]          # run3[:, k] covers weeks k+1..k+3
    withdrawn = run3[:, : WITHDRAW_LAST_WEEK - 2].any(1)
    withdraw_week = np.where(withdrawn, run3.argmax(1) + 3, np.nan)
    active_s = tt[None, :] <= np.nan_to_num(withdraw_week, nan=W)[:, None]  # records stop after withdrawal

    # --- demographics (independent of traits) ------------------------------
    gender = rng.choice(["Female", "Male", "Non-binary/undisclosed"], n, p=[0.51, 0.47, 0.02])
    age_band = rng.choice(["18-20", "21-24", "25+"], n, p=[0.62, 0.27, 0.11])
    disability = rng.random(n) < 0.12
    deprivation = rng.integers(1, 6, n)
    commuter = rng.random(n) < 0.35

    home = rng.integers(0, len(DEPARTMENTS), n)
    year = rng.choice([1, 2, 3], n, p=[0.40, 0.33, 0.27])
    term_year = int(p.term[:4])

    # --- enrolments: 3 home-department subjects + 1-2 electives ----------
    n_subjects = rng.choice([4, 5], n)
    dept_of = np.array([DEPARTMENTS.index(s[2]) for s in SUBJECTS])
    es, ej = [], []
    for i in range(n):
        own = np.where(dept_of == home[i])[0]
        elect = rng.choice(np.where(dept_of != home[i])[0], n_subjects[i] - len(own), replace=False)
        for j in np.concatenate([own, np.sort(elect)]):
            es.append(i)
            ej.append(int(j))
    es, ej = np.array(es), np.array(ej)
    E = len(es)

    # --- sections, timetable, teachers ------------------------------------
    esec = np.empty(E, dtype=int)
    sections = []  # (section_id, subject index, slot indices)
    for j in range(n_subj):
        idx = rng.permutation(np.where(ej == j)[0])
        k = math.ceil(len(idx) / SECTION_SIZE)
        for q in range(k):
            while True:
                slots = rng.choice(len(SLOTS), 2, replace=False)
                if SLOTS[slots[0]][0] != SLOTS[slots[1]][0]:
                    break
            esec[idx[q::k]] = len(sections)
            sections.append((f"{SUBJECTS[j][0]}-{p.term}-{q + 1:02d}", j, tuple(sorted(slots))))

    teachers, section_teacher = [], {}
    for d in range(len(DEPARTMENTS)):
        dept_secs = [s for s, sec in enumerate(sections) if dept_of[sec[1]] == d]
        n_t = math.ceil(len(dept_secs) / 3)
        first = len(teachers)
        for _ in range(n_t):
            teachers.append((f"T{len(teachers) + 1:03d}", _name(rng), "teacher"))
        for q, s in enumerate(dept_secs):
            section_teacher[s] = teachers[first + q % n_t][0]
    teachers += [("A001", _name(rng), "advisor"), ("A002", _name(rng), "advisor"),
                 ("ADM01", _name(rng), "admin")]

    # --- per-enrolment latent state ---------------------------------------
    aff = rng.normal(0, 0.35, E)
    struggle = np.zeros(E, dtype=bool)
    for i in np.where(arch == A["content"])[0]:
        idx = np.where(es == i)[0]
        w = subj_diff[ej[idx]] + 1.0
        struggle[rng.choice(idx, rng.integers(1, 3), replace=False, p=w / w.sum())] = True
    aff[struggle] = rng.normal(-1.0, 0.3, struggle.sum())

    s = es
    since_e = since[s]
    tm = (arch[s] == A["time"])[:, None] * since_e          # time-management drift (weeks since onset)
    content_drift = struggle[:, None] * 0.07 * since_e      # material outpaces the student
    eng_e = eng[s] + 0.3 * aff[:, None] + rng.normal(0, 0.15 * p.noise, (E, W))

    hard = np.zeros((n_subj, W))
    hard_week = rng.choice(HARD_WEEK_CANDIDATES, n_subj)
    hard[np.arange(n_subj), hard_week - 1] = HARD_WEEK_BUMP
    skill = (ability[s][:, None] + aff[:, None] + 0.3 * eng_e - subj_diff[ej][:, None]
             - hard[ej] - content_drift - 0.05 * tm)
    active = active_s[s]

    # --- optional: teacher actions with planted effects (separate random stream: default output unchanged) ----
    org_boost = np.zeros((E, W))
    treated_week, action_idx = np.zeros(E, dtype=int), np.full(E, -1)
    if p.interventions:
        rng_i = np.random.default_rng([p.seed, 2])
        struggle_e, time_e = struggle[:, None], (arch[s] == A["time"])[:, None]
        for r in REVIEW_WEEKS:
            wi = r - 1
            eligible = (treated_week == 0) & active[:, wi]
            # what a teacher can see: weak marks (skill proxy) and low engagement, plus judgement noise
            need = np.where(eligible, -skill[:, wi] - 0.5 * eng_e[:, wi] + rng_i.normal(0, 0.5, E), -np.inf)
            matched = np.select([(shock_week[s] <= r) & (shock_sev[s] > 0), tm[:, wi] >= 1.0, struggle,
                                 (arch[s] == A["disengage"]) & (since_e[:, wi] >= 1)], [3, 1, 0, 2], default=-1)
            guess, careful = rng_i.integers(0, len(ACTIONS), E), rng_i.random(E) < P_MATCHED_ACTION
            pick = np.argsort(-need)[: int(REVIEW_SHARE * eligible.sum())]
            treated_week[pick] = r
            action_idx[pick] = np.where((matched >= 0) & careful, matched, guess)[pick]
        ramp = np.clip((tt[None, :] - treated_week[:, None]) / RAMP_WEEKS, 0, 1) * (treated_week > 0)[:, None]
        ramp = ramp * p.intervention_effect
        is_a = [(action_idx == k)[:, None] for k in range(len(ACTIONS))]
        shock_now = (tt[None, :] >= shock_week[s][:, None]) & (shock_sev[s] > 0)[:, None]
        d_skill = ramp * is_a[0] * np.where(struggle_e, *EFFECT["tutoring_skill"])
        d_eng = (ramp * is_a[2] * np.where((arch[s] == A["disengage"])[:, None], *EFFECT["checkin_engagement"])
                 + ramp * is_a[3] * np.where(shock_now, *EFFECT["wellbeing_engagement"]))
        org_boost = ramp * is_a[1] * EFFECT["deadline_organisation"]
        tm_new = tm * (1 - ramp * is_a[1] * time_e * EFFECT["deadline_drift_cut"])
        skill = skill + d_skill + 0.3 * d_eng + 0.05 * (tm - tm_new)
        eng_e, tm = eng_e + d_eng, tm_new

    # --- optional: quiz topics and student strengths by topic -------------------------------------------------
    topic_aff = np.zeros((E, N_TOPICS))
    if p.topics:
        topic_aff = np.random.default_rng([p.seed, 3]).normal(0, TOPIC_SD, (E, N_TOPICS))

    if p.interventions:
        # Observation noise gets its own stream so replicate worlds share students and actions but not noise
        # (a sampler such as negative_binomial consumes a parameter-dependent number of draws).
        rng = np.random.default_rng([p.seed, 4, p.obs_replicate])

    # --- indicator 1: attendance (2 classes per week) ---------------------
    slot_idx = np.array([sec[2] for sec in sections])                 # S x 2
    slot_eff = np.array([[SLOTS[k][2] for k in row] for row in slot_idx])
    slot_day = np.array([[SLOTS[k][0] for k in row] for row in slot_idx])
    logit = (1.5 + 1.4 * eng_e[:, :, None] + att_habit[s][:, None, None] + slot_eff[esec][:, None, :]
             - (p.bias * COMMUTER_ATTENDANCE_PENALTY * commuter[s])[:, None, None])
    present = rng.random(logit.shape) < sigmoid(logit)
    e_i, w_i, k_i = np.nonzero(np.broadcast_to(active[:, :, None], logit.shape))
    day = 7 * w_i + slot_day[esec[e_i], k_i]
    attendance = pd.DataFrame({
        "e": e_i, "class_date": pd.Timestamp(p.start_date) + pd.to_timedelta(day, "D"),
        "present": present[e_i, w_i, k_i],
    })

    # --- indicator 4: LMS activity -------------------------------------------------
    mu = np.exp(3.5 + 0.6 * eng_e + 0.2 * ability[s][:, None] + lms_habit[s][:, None])
    weekly = rng.negative_binomial(2.0, 2.0 / (2.0 + mu))
    daily = rng.multinomial(weekly, DAY_WEIGHTS)                        # E x W x 7
    minutes = np.rint(daily * rng.gamma(3.0, 0.5, daily.shape)).astype(int)
    e_i, w_i, d_i = np.nonzero((daily > 0) & active[:, :, None])
    activity = pd.DataFrame({
        "e": e_i, "activity_date": pd.Timestamp(p.start_date) + pd.to_timedelta(7 * w_i + d_i, "D"),
        "clicks": daily[e_i, w_i, d_i], "minutes": minutes[e_i, w_i, d_i],
    })

    # --- indicator 2: assessments ---------------------------------------------
    Q = np.array(QUIZ_WEEKS) - 1
    q_take = (rng.random((E, len(Q))) < sigmoid(2.5 + 1.5 * eng_e[:, Q])) & active[:, Q]
    quiz_topic = np.arange(len(Q)) % N_TOPICS
    q_skill = skill[:, Q] + topic_aff[:, quiz_topic] if p.topics else skill[:, Q]
    q_pct = sigmoid(0.55 + 0.9 * q_skill + rng.normal(0, 0.45 * p.noise, (E, len(Q))))
    q_score = np.round(q_pct * QUIZ_MAX * 2) / 2

    X = np.array([MIDTERM_WEEK, FINAL_WEEK]) - 1
    x_take = (rng.random((E, 2)) < sigmoid(3.5 + 1.5 * eng_e[:, X])) & active[:, X]
    x_pct = sigmoid(0.55 + 0.9 * skill[:, X] + exam_trait[s][:, None]
                    + rng.normal(0, 0.35 * p.noise, (E, 2)))
    x_max = np.array([MIDTERM_MAX, FINAL_MAX])
    x_score = np.round(x_pct * x_max * 2) / 2

    parts = []
    for q, w in enumerate(QUIZ_WEEKS):
        e_i = np.where(q_take[:, q])[0]
        parts.append(pd.DataFrame({"e": e_i, "assessment_id": f"Q{q + 1:02d}", "week": w, "type": "quiz",
                                   "score": q_score[e_i, q], "max_score": QUIZ_MAX}))
    for q, (aid, typ) in enumerate([("MID", "midterm"), ("FIN", "final")]):
        e_i = np.where(x_take[:, q])[0]
        parts.append(pd.DataFrame({"e": e_i, "assessment_id": aid, "week": X[q] + 1, "type": typ,
                                   "score": x_score[e_i, q], "max_score": x_max[q]}))
    assessments = pd.concat(parts, ignore_index=True)

    # --- indicator 3: assignments and submissions -------------------------
    AW = np.array(ASSIGNMENT_WEEKS) - 1
    shape = (E, len(AW))
    o, ee, tmw, skw = org[s][:, None] + org_boost[:, AW], eng_e[:, AW], tm[:, AW], skill[:, AW]
    missing = rng.random(shape) < sigmoid(-3.0 - 0.8 * o - 0.9 * ee + 0.15 * tmw)
    late = ~missing & (rng.random(shape) < sigmoid(-1.6 - 1.2 * o - 0.4 * ee + 0.35 * tmw))
    days_late = np.where(
        late, np.minimum(21, 1 + np.floor(rng.exponential(1.0 + 0.6 * np.clip(-o, 0, None) + 0.15 * tmw))), 0)
    hours_late = 24 * (days_late - 1) + rng.uniform(0.05, 24, shape)
    hours_early = np.clip(rng.exponential(6 + 18 * sigmoid(o), shape), 1 / 60, 24 * 6)
    offset_h = np.where(late, hours_late, -hours_early)
    grade = 100 * sigmoid(0.7 + 0.8 * skw + rng.normal(0, 0.5 * p.noise, shape))
    grade = np.round(grade * (1 - np.minimum(0.5, 0.05 * days_late)), 1)
    grade[missing] = np.nan

    sec_ids = [sec[0] for sec in sections]
    friday_2359 = pd.Timestamp(p.start_date) + pd.Timedelta(days=4, hours=23, minutes=59)  # week-1 deadline
    weight = round(ASSIGNMENT_SHARE / len(AW), 4)
    assignments = pd.DataFrame(
        [(f"{sid}-A{a + 1}", sid, friday_2359 + pd.Timedelta(weeks=int(w)), weight)
         for sid in sec_ids for a, w in enumerate(AW)],
        columns=["assignment_id", "section_id", "due_at", "weight"])
    e_i, a_i = np.nonzero(active[:, AW])
    due = friday_2359 + pd.to_timedelta(AW[a_i], "W")
    submissions = pd.DataFrame({
        "e": e_i, "assignment_id": [f"{sec_ids[esec[e]]}-A{a + 1}" for e, a in zip(e_i, a_i, strict=True)],
        "submitted_at": (due + pd.to_timedelta(offset_h[e_i, a_i], "h")).floor("min"),
        "grade": grade[e_i, a_i],
        "status": np.select([missing[e_i, a_i], late[e_i, a_i]], ["missing", "late"], "on_time"),
    })
    submissions.loc[submissions["status"] == "missing", "submitted_at"] = pd.NaT

    # --- outcomes ---------------------------------------------------------------
    quiz_part = np.where(q_take, q_pct, 0).mean(1)
    assign_part = np.nan_to_num(grade / 100).mean(1)
    exam_part = np.where(x_take, x_pct, 0)
    final_mark = np.round(100 * (QUIZ_SHARE * quiz_part + ASSIGNMENT_SHARE * assign_part
                                 + MIDTERM_SHARE * exam_part[:, 0] + FINAL_SHARE * exam_part[:, 1]), 1)
    w_e = withdrawn[s]
    result = np.select([w_e, final_mark >= DISTINCTION_MARK, final_mark >= PASS_MARK],
                       ["Withdrawn", "Distinction", "Pass"], "Fail")
    final_mark = np.where(w_e, np.nan, final_mark)

    # --- assemble ---------------------------------------------------------------
    sid = np.array([f"{p.term}-S{i + 1:05d}" for i in range(n)])
    enrol_keys = pd.DataFrame({"student_id": sid[es], "section_id": np.array(sec_ids)[esec]})

    def keyed(df):
        out = pd.concat([enrol_keys.iloc[df["e"].to_numpy()].reset_index(drop=True),
                         df.drop(columns="e").reset_index(drop=True)], axis=1)
        return out

    cause = np.array(["none"] * E, dtype=object)
    for a, c in CAUSES.items():
        cause[arch[s] == A[a]] = c
    cause[(arch[s] == A["content"]) & ~struggle] = "none"
    cause[background[s]] = "shock"
    onset_e = np.where(cause == "none", np.nan, onset[s])

    extra: dict[str, pd.DataFrame] = {}
    if p.interventions:
        t_idx = np.where(treated_week > 0)[0]
        start = pd.Timestamp(p.start_date)
        extra["interventions"] = pd.DataFrame({
            "student_id": enrol_keys["student_id"].to_numpy()[t_idx],
            "section_id": enrol_keys["section_id"].to_numpy()[t_idx],
            "week": treated_week[t_idx], "action": np.array(ACTIONS)[action_idx[t_idx]],
            "action_date": (start + pd.to_timedelta(7 * (treated_week[t_idx] - 1) + 3, "D")).strftime("%Y-%m-%d"),
            "teacher_id": [section_teacher[esec[e]] for e in t_idx]})
    if p.topics:
        topic_names = {j: SUBJECT_TOPICS[SUBJECTS[j][0]] for j in range(n_subj)}
        extra["assessment_topics"] = pd.DataFrame(
            [(SUBJECTS[j][0], f"Q{q + 1:02d}", topic_names[j][q % N_TOPICS]) for j in range(n_subj)
             for q in range(len(QUIZ_WEEKS))], columns=["subject_id", "assessment_id", "topic"])
        e_rep = np.repeat(np.arange(E), N_TOPICS)
        extra["topic_truth"] = pd.DataFrame({
            "student_id": enrol_keys["student_id"].to_numpy()[e_rep],
            "section_id": enrol_keys["section_id"].to_numpy()[e_rep],
            "topic": [topic_names[ej[e]][k] for e in range(E) for k in range(N_TOPICS)],
            "topic_aff": topic_aff.ravel().round(3)})

    return {
        **extra,
        "teachers": pd.DataFrame(teachers, columns=["teacher_id", "name", "role"]),
        "students": pd.DataFrame({"student_id": sid, "cohort": (term_year - year + 1).astype(str),
                                  "programme": [PROGRAMMES[DEPARTMENTS[h]] for h in home], "year": year}),
        "subjects": pd.DataFrame(SUBJECTS, columns=["subject_id", "name", "department", "difficulty"]),
        "sections": pd.DataFrame({
            "section_id": sec_ids, "subject_id": [SUBJECTS[sec[1]][0] for sec in sections], "term": p.term,
            "teacher_id": [section_teacher[q] for q in range(len(sections))]}),
        "enrolments": enrol_keys,
        "attendance": keyed(attendance),
        "assessments": keyed(assessments),
        "assignments": assignments,
        "submissions": keyed(submissions),
        "activity": keyed(activity),
        "outcomes": enrol_keys.assign(final_mark=final_mark, result=result),
        "demographics": pd.DataFrame({
            "student_id": sid, "gender": gender, "age_band": age_band, "disability": disability,
            "deprivation_band": deprivation, "commuter": commuter}),
        "synthetic_truth": enrol_keys.assign(
            subject_id=[SUBJECTS[j][0] for j in ej], archetype=np.array(ARCHETYPES)[arch[s]],
            primary_cause=cause, onset_week=onset_e, withdraw_week=withdraw_week[s],
            struggle_subject=struggle, hard_week=hard_week[ej],
            ability=ability[s].round(3), engagement=eng0[s].round(3), organisation=org[s].round(3),
            affinity=aff.round(3), shock_week=np.where(np.isfinite(shock_week[s]), shock_week[s], np.nan),
            shock_severity=shock_sev[s].round(3)),
    }


def _name(rng) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


# ---------------------------------------------------------------------------
# Output formatting and data mess
# ---------------------------------------------------------------------------


def to_csv_frames(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Format dates/timestamps as the strings a source system would export."""
    out = {k: v.copy() for k, v in tables.items()}
    ts = f"%Y-%m-%dT%H:%M:%S{UTC_OFFSET}"
    out["attendance"]["class_date"] = out["attendance"]["class_date"].dt.strftime("%Y-%m-%d")
    out["attendance"]["present"] = out["attendance"]["present"].astype("Int64")
    out["activity"]["activity_date"] = out["activity"]["activity_date"].dt.strftime("%Y-%m-%d")
    out["assignments"]["due_at"] = out["assignments"]["due_at"].dt.strftime(ts)
    out["submissions"]["submitted_at"] = out["submissions"]["submitted_at"].dt.strftime(ts)
    return out


def inject_mess(frames: dict[str, pd.DataFrame], seed: int) -> dict:
    """Add realistic data-quality problems in place; returns a log of what was injected."""
    rng = np.random.default_rng([seed, 1])  # separate stream: mess on/off leaves clean data unchanged
    log = {}
    att, sub, ass = frames["attendance"], frames["submissions"], frames["assessments"]

    # ~3% of attendance marks not recorded
    idx = rng.choice(len(att), int(0.03 * len(att)), replace=False)
    att.loc[idx, "present"] = pd.NA
    log["attendance_missing_present"] = len(idx)

    # Mixed date formats: some rows exported as DD/MM/YYYY
    idx = rng.choice(len(att), int(0.05 * len(att)), replace=False)
    att.loc[idx, "class_date"] = pd.to_datetime(att.loc[idx, "class_date"]).dt.strftime("%d/%m/%Y")
    log["attendance_ddmmyyyy_dates"] = len(idx)
    has_ts = sub.index[sub["submitted_at"].notna()].to_numpy()
    idx = rng.choice(has_ts, int(0.04 * len(has_ts)), replace=False)
    sub.loc[idx, "submitted_at"] = (pd.to_datetime(sub.loc[idx, "submitted_at"].str[:19])
                                    .dt.strftime("%d/%m/%Y %H:%M"))
    log["submission_ddmmyyyy_timestamps"] = len(idx)

    # One section lost the marks for one quiz
    sec = rng.choice(sorted(ass["section_id"].unique()))
    m = (ass["section_id"] == sec) & (ass["assessment_id"] == "Q05")
    ass.loc[m, "score"] = np.nan
    log["missing_quiz_marks"] = {"section_id": sec, "assessment_id": "Q05", "rows": int(m.sum())}

    # Typos: a few quiz scores entered x10
    quiz = ass.index[(ass["type"] == "quiz") & ass["score"].gt(1)].to_numpy()
    idx = rng.choice(quiz, 8, replace=False)
    ass.loc[idx, "score"] = ass.loc[idx, "score"] * 10
    log["out_of_range_scores"] = len(idx)

    # Duplicates: exact repeats, plus a few conflicting re-entries
    dup = att.iloc[rng.choice(len(att), int(0.005 * len(att)), replace=False)]
    conflict = att.iloc[rng.choice(len(att), 5, replace=False)].copy()
    conflict["present"] = 1 - conflict["present"].fillna(0)
    frames["attendance"] = pd.concat([att, dup, conflict], ignore_index=True)
    log["attendance_duplicates"] = len(dup)
    log["attendance_conflicting_duplicates"] = len(conflict)
    sub_dup = sub.iloc[rng.choice(len(sub), 15, replace=False)]
    frames["submissions"] = pd.concat([sub, sub_dup], ignore_index=True)
    log["submission_duplicates"] = len(sub_dup)
    return log


def intervention_truth(p: Params, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Expected effect of each logged action: mean over replicate noise realisations of the world with the action
    minus the world without it. Students, actions and timing are identical across replicates; only the
    observation noise differs, so the result is the true average effect without sampling noise from one draw."""
    key = ["student_id", "section_id"]
    reps = range(p.truth_replicates)
    mark = {w: [] for w in ("on", "off")}
    risk = {w: [] for w in ("on", "off")}
    for r in reps:
        for world, effect in (("on", p.intervention_effect), ("off", 0.0)):
            out = generate(replace(p, obs_replicate=r, intervention_effect=effect))["outcomes"].set_index(key)
            mark[world].append(out["final_mark"])
            risk[world].append(out["result"].isin(["Fail", "Withdrawn"]).astype(float))
    d_mark = pd.concat(mark["on"], axis=1).mean(axis=1) - pd.concat(mark["off"], axis=1).mean(axis=1)
    d_risk = pd.concat(risk["on"], axis=1).mean(axis=1) - pd.concat(risk["off"], axis=1).mean(axis=1)
    iv = tables["interventions"].set_index(key)
    cause = tables["synthetic_truth"].set_index(key)["primary_cause"]
    return iv[["action", "week"]].assign(
        hidden_cause=cause.reindex(iv.index), true_effect_mark=d_mark.reindex(iv.index),
        true_effect_atrisk=d_risk.reindex(iv.index)).reset_index()


def write_run(p: Params, out_dir: Path) -> tuple[Path, dict[str, pd.DataFrame]]:
    tables = generate(p)
    if p.interventions and p.intervention_effect != 0:
        tables["intervention_truth"] = intervention_truth(p, tables)
    frames = to_csv_frames(tables)
    mess_log = inject_mess(frames, p.seed) if p.mess else {}
    run_dir = out_dir / p.run_id()
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(run_dir / f"{name}.csv", index=False, lineterminator="\n")
    manifest = {
        "run_id": p.run_id(), "params": asdict(p),
        "row_counts": {k: len(v) for k, v in frames.items()}, "mess": mess_log,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return run_dir, tables


def parse_mix(text: str) -> dict[str, float]:
    mix = dict(DEFAULT_MIX)
    for item in filter(None, text.split(",")):
        key, val = item.split("=")
        if key not in mix:
            raise argparse.ArgumentTypeError(f"unknown archetype {key!r}; choose from {ARCHETYPES}")
        mix[key] = float(val)
    return mix


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bias", choices=["off", "on"], default="off")
    ap.add_argument("--archetype-mix", type=parse_mix, default=dict(DEFAULT_MIX),
                    help="overrides, e.g. 'shock=0.10,steady=0.50' (renormalised)")
    ap.add_argument("--shock-rate", type=float, default=0.03)
    ap.add_argument("--mess", choices=["off", "on"], default="on")
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--term", default="2026-T1")
    ap.add_argument("--start-date", type=date.fromisoformat, default=date(2026, 9, 7))
    ap.add_argument("--interventions", choices=["off", "on"], default="off",
                    help="teachers act on students who look in need, with planted effects (writes interventions.csv "
                         "and the exact effects in intervention_truth.csv)")
    ap.add_argument("--intervention-effect", type=float, default=1.0, help="scale of the planted effects (0 = none)")
    ap.add_argument("--topics", choices=["off", "on"], default="off",
                    help="tag quizzes with topics and give students topic strengths")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "synthetic")
    a = ap.parse_args(argv)
    if a.start_date.weekday() != 0:
        ap.error("--start-date must be a Monday")

    p = Params(students=a.students, seed=a.seed, bias=a.bias == "on", archetype_mix=a.archetype_mix,
               shock_rate=a.shock_rate, mess=a.mess == "on", noise=a.noise, term=a.term,
               start_date=a.start_date, interventions=a.interventions == "on",
               intervention_effect=a.intervention_effect, topics=a.topics == "on")
    run_dir, tables = write_run(p, a.out)

    from etl.realism import check, compute_metrics  # local import keeps sklearn off the import path

    metrics = compute_metrics(tables)
    (run_dir / "realism.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"wrote {run_dir}")
    for name, value, band, ok in check(metrics):
        print(f"  {'ok  ' if ok else 'FAIL'} {name:<28} {value:>8.3f}   target {band}")


if __name__ == "__main__":
    main()
