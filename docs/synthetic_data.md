# Synthetic Data Generator

`etl/generate_synthetic.py` simulates one 16-week college term in which the true causes of academic risk are known. The data is fully synthetic. The generator is reproducible from a seed, and the answer key it writes (`synthetic_truth.csv`) is used later to measure prediction, explanation and profile accuracy.

## Running it

```bash
python tasks.py generate --seed 42                     # or: make generate ARGS="--seed 42"
python -m etl.generate_synthetic --seed 7 --term 2027-T1 --start-date 2027-01-11
python -m etl.generate_synthetic --seed 42 --bias on    # Phase 9 proof test
python -m etl.generate_synthetic --seed 99 --archetype-mix shock=0.10,steady=0.50 --noise 1.5   # robustness term
```

| Flag | Default | Meaning |
|---|---|---|
| `--students` | 1500 | number of students |
| `--seed` | 42 | RNG seed; same seed and flags give byte-identical CSVs |
| `--bias` | `off` | `on`: commuters lose attendance (not ability), see below |
| `--archetype-mix` | see table | partial overrides, e.g. `shock=0.10`, renormalised to sum to 1 |
| `--shock-rate` | 0.03 | share of steady/high-performing students hit by a milder, unplanned shock |
| `--mess` | `on` | inject data-quality problems into the CSVs |
| `--noise` | 1.0 | multiplier on observation noise (higher = harder to predict) |
| `--term`, `--start-date` | `2026-T1`, 2026-09-07 | term label and its first Monday |
| `--out` | `data/synthetic/` | output root |

Output goes to `data/synthetic/<run_id>/`, where `run_id` = `<term>_seed<seed>_bias-<on|off>`. A short parameter hash is appended when any other flag differs from its default.

| File | Content |
|---|---|
| `teachers, students, subjects, sections, enrolments` | reference data (source IDs; pseudonymised in Phase 2) |
| `attendance` | one row per student per class (2 classes per week); `present` is 1/0 or blank |
| `assessments` | 12 quizzes (/20), midterm in week 8 (/50), final exam in week 16 (/100); quizzes not taken have no row |
| `assignments, submissions` | 4 assignments per section, due Friday 23:59 in weeks 3, 6, 10, 14; status `on_time` / `late` / `missing` |
| `activity` | daily LMS clicks and minutes (only days with activity) |
| `outcomes` | final mark and `Distinction` / `Pass` / `Fail` / `Withdrawn` (labels only) |
| `demographics` | protected attributes, for bias monitoring only |
| `synthetic_truth` | **answer key** per student×subject: archetype, primary cause, onset week, hidden traits, hard week |
| `manifest.json` | parameters, row counts, log of injected mess |
| `realism.json` | realism metrics for the run |

## College structure

- 12 subjects in 4 departments (Science, Computing, Business, Humanities), each with a difficulty from −0.2 to 0.7.
- Each student belongs to one department's programme and takes all 3 of its subjects, plus 1–2 electives (4–5 subjects in total).
- Sections hold about 55 students, have 2 timetable slots per week, and are taught by about 3 sections per teacher. Two advisors and one admin are added for the later role-based access phases.

## Hidden traits

Each student has `ability`, `engagement`, `organisation`, a per-subject `affinity`, and independent habit terms for attendance, LMS use and exams. Engagement is mildly correlated with ability. Trait means depend on the student's archetype:

| Archetype | Share | Signature | `primary_cause` |
|---|---|---|---|
| steady | 55% | stable, average | `none` (or `shock` if hit by a background shock) |
| high | 15% | high ability, engagement and organisation | `none` |
| content | 10% | strongly negative affinity in 1–2 (harder) subjects; scores there fall over time; attendance stays normal | `content` in those subjects, `none` elsewhere |
| time | 8% | low organisation; lateness rises after the onset week and scores slip as the student falls behind; attendance stays good (**the brief's example**) | `time_management` |
| disengage | 7% | engagement declines 0.15–0.30 per week from the onset week, so every indicator erodes | `disengagement` |
| shock | 5% | engagement drops by 1.6–3.0 at the shock week (weeks 5–12) | `shock` |

## Generative model

Weekly engagement for student *i* in week *t* (AR(1) noise, ρ = 0.6):

```
eng(i,t)   = engagement − decline·(t − onset)⁺ − severity·[t ≥ shock_week] + noise
eng_e(i,s,t) = eng(i,t) + 0.3·affinity(i,s) + noise        # per subject
skill(i,s,t) = ability + affinity + 0.3·eng_e − difficulty(s) − hard_week_bump(s,t)
               − 0.07·(t − onset)⁺·[content struggle] − 0.05·(t − onset)⁺·[time management]
```

| Indicator | Model |
|---|---|
| Attendance | Bernoulli, `sigmoid(1.5 + 1.4·eng_e + attendance_habit + slot_effect − 0.7·commuter·[bias on])`. Early and Friday-afternoon slots are penalised. |
| Activity | weekly clicks ~ NegBin(r=2, mean = `exp(3.5 + 0.6·eng_e + 0.2·ability + lms_habit)`), split over weekdays; minutes ≈ 1.5 × clicks |
| Quizzes | taken with p = `sigmoid(2.5 + 1.5·eng_e)`; score = `20·sigmoid(0.55 + 0.9·skill + noise)` |
| Exams | taken with p = `sigmoid(3.5 + 1.5·eng_e)`; score adds a per-student exam trait |
| Submissions | missing: `sigmoid(−3 − 0.8·org − 0.9·eng_e + 0.15·tm)`; late: `sigmoid(−1.6 − 1.2·org − 0.4·eng_e + 0.35·tm)` where `tm` = weeks since onset for the time archetype; days late ~ 1 + Exp; grade loses 5% per day late (capped at 50%) |

**Hard weeks.** Each subject has one cohort-wide hard week (a quiz week in 5–13, excluding the midterm week), when everyone's skill drops by 0.9. This shows up as a sharp dip in the subject's median quiz score.

**Outcome.** The final mark is 10% quizzes + 30% assignments + 20% midterm + 40% final exam. Missed work counts as 0. Distinction ≥ 70, Pass ≥ 40, otherwise Fail. A student is **Withdrawn** (in every subject) if weekly engagement stays below −1.5 for 3 consecutive weeks, with the third week no later than week 14. Their records stop after the withdrawal week and they get no final mark.

## Interventions and topics (`--interventions on`, `--topics on`)

Both are off by default, and with them off the output is byte-identical to earlier runs (they draw from separate
random streams). Used for the enhancements ([enhancements.md](enhancements.md)).

- **`--interventions on`:** in weeks 5, 7 and 9, teachers act on the 6% of still-untreated enrolments who look most in
  need (a noisy mix of weak marks and low engagement), choosing one of four playbook actions (75% of the time the one
  that fits the hidden cause). Each action then changes the student's latent state from the following week:
  tutoring raises skill (a lot for content-struggle students), deadline planning cuts time-management drift and
  raises organisation, a personal check-in raises engagement, a wellbeing check-in restores engagement during a
  shock. Writes `interventions.csv` (what teachers logged) and `intervention_truth.csv` (the exact expected effect
  of each action on final mark and on the chance of Fail or Withdraw, averaged over `truth_replicates` = 10 noise
  realisations of the world with and without the action). `--intervention-effect 0` plants no effect.
- **`--topics on`:** each subject has 5 topics, quizzes cycle through them (`assessment_topics.csv`), and students
  have hidden strengths per topic (`topic_truth.csv`) that shift their quiz marks.

## Bias flag

Demographics (gender, age band, disability, deprivation band, commuter) are drawn independently of every trait. With `--bias on`, commuters get a −0.7 attendance-logit penalty. Their ability, scores and outcomes are unchanged (a test asserts identical outcomes), so any model that leans on attendance will over-flag commuters. Phase 9 must detect this.

## Data mess (`--mess on`)

Mess is applied only to the written CSVs, using its own RNG stream. The clean tables and the answer key are unaffected. Every injection is counted in `manifest.json → mess`.

| Problem | Amount (seed 42) |
|---|---|
| Attendance `present` blank | 3% of rows |
| Attendance dates as `DD/MM/YYYY` | 5% of rows |
| Submission timestamps as `DD/MM/YYYY HH:MM` (no UTC offset) | 4% of submitted rows |
| One section with all `Q05` marks blank | 1 section |
| Quiz scores entered ×10 (out of range) | 8 rows |
| Exact duplicate attendance rows | 0.5% |
| Conflicting duplicate attendance rows (flipped `present`) | 5 |
| Duplicate submission rows | 15 |

## Realism targets

`etl/realism.py` computes these checks on every run. They are printed by the CLI and asserted in `tests/test_synthetic.py`. Values are for seed 42; seeds 1, 2, 7 and 123 also pass.

| Check | Target | Seed 42 |
|---|---|---|
| Fail + Withdrawn rate | 20–25% | 24.4% (Fail 20.1%, Withdrawn 4.4%) |
| Attendance ↔ final mark correlation | 0.40–0.50 | 0.49 |
| Naive model AUC on whole-term averages (no exams) | ≤ 0.95 | 0.94 |
| Brief example present (attendance ≥ 80%, quiz average down ≥ 10 points, ≥ 2 late) | ≥ 20 | 189 enrolments, 72% from the time archetype |

The full report with charts is in [`notebooks/01_realism_report.ipynb`](../notebooks/01_realism_report.ipynb).

## Known simplifications

- Quiz average ↔ final mark correlation is high (≈ 0.9) because a single latent skill drives all assessments. Real data is usually 0.6–0.8. Use `--noise` above 1 to make a term harder.
- Shocks are persistent (no recovery) and interventions have no effect until Phase 10 adds them.
- Withdrawal happens at the student level: an engagement collapse withdraws the student from every subject.
