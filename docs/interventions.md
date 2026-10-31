# Interventions and teacher feedback (Phase 8)

LearnPulse turns a flag into **suggested next steps** and records the teacher's **judgement** and
**actions**. Teachers decide; the system only suggests.

```bash
python tasks.py profiles            # fit behaviour profiles for the latest model -> docs/profiles.md
python tasks.py predict             # stores profiles for every High/Medium prediction (ml.profiles)
python tasks.py simulate-feedback   # demo feedback + logged actions (marked simulated)
```

## 1. Behaviour profiles

[`ml/cluster_profiles.py`](../ml/cluster_profiles.py) groups flagged students by *why* they are flagged and how
their behaviour is changing, into four profiles: **Content struggle**, **Time management**, **Disengaging** and
**Sudden drop**. Clusters are named from their centroids by fixed rules, without the answer key.

Validation on the test term, against the synthetic answer key, is in [profiles.md](profiles.md). The
profile matches the true cause for about half of flagged students with a known cause (chance is about 25%).
Content struggle and time management are recognised well; disengagement and sudden shocks are often confused,
because both show up as falling attendance and activity. **Profiles are a hint, not a diagnosis.**

## 2. Intervention playbook

[`ml/playbook.yaml`](../ml/playbook.yaml) maps the student's top reasons, profile and priority to actions. The
API re-reads the file whenever it changes, so edits apply on the next request with no retraining or restart.

| Signal | Suggested actions |
|---|---|
| Marks low or falling | tutoring or office hours; targeted practice set |
| Late submissions | deadline-planning check-in; staged deadlines |
| Outstanding work | catch-up plan; deadline-planning check-in |
| Attendance | conversation about attending; personal check-in |
| Online activity | point to online materials; personal check-in |
| Profile: Time management | deadline planning; staged deadlines |
| Profile: Sudden drop | private wellbeing check-in; offer student-services support |
| High priority | personal check-in |
| Anything else (fallback) | personal check-in |

**How suggestions are chosen.** Rules are scored and the top 3 actions are shown:
- a rule matching the rank-*r* reason scores `weight × (4 − r) / 3`;
- a profile rule scores `weight × profile confidence`;
- a priority rule scores `weight`.

Each suggestion carries a **"because"**: the student's actual reason ("2 of 2 assignments submitted late") or
the profile pattern. The fallback rule means every High/Medium student gets at least one suggestion; Low gets
none.

The brief's example student gets three suggestions at week 7: *Tutoring or office hours* (because of an
average assignment grade of 32/100), *Targeted practice set*, and *Deadline-planning check-in* (because the
pattern suggests time management).

## 3. Feedback and actions

On **Student Detail**, the teacher sees the suggestions, each with a **Log as done** button, a **Log a different
action** form, and a **"Does this match what you see?"** form with the choices Agree, Already aware, Disagree
and Not relevant, plus a note. Both appear straight away in the student's **History**. The priority lists gain
**Profile**, **Reviewed** and **Actions** columns and a **Not yet reviewed** filter.

| Table | Holds |
|---|---|
| `ml.profiles` | profile and confidence per High/Medium prediction (recomputed with predictions) |
| `ml.feedback` | verdict and note, plus what the teacher was shown (week, priority, probability, model version) |
| `ml.interventions` | action (playbook id or `other`), date, week, note, teacher |

Feedback and actions **survive model re-runs**: the prediction link is cleared rather than cascaded, and the
row keeps what the teacher saw.

## 4. Model health: agreement

**Agreement** is (Agree + Already aware) ÷ (Agree + Already aware + Disagree), with "Not relevant" excluded.
`GET /model/feedback` and the **Model Health** page show agreement by week and the latest 50 "Disagree" cases,
with notes, for review.

## 5. Simulated feedback (demo only)

[`ml/simulate_feedback.py`](../ml/simulate_feedback.py) makes teachers review about 60% of their flagged
students in weeks 4, 6, 8, 10 and 12:

- **Student really ends at risk:** they agree 70% of the time and were already aware 20% of the time.
- **Student ends fine:** they disagree 50% of the time.
- **Actions:** 60% of agreeing reviews log the top suggestion.

Rows are marked `simulated`, and re-running replaces only simulated rows. On the test term this gives about
79% agreement, rising through the term as the model sees more evidence.
