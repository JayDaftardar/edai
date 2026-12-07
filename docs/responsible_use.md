# Responsible-use policy

A template for an institution adopting LearnPulse. It describes how the system is meant to be used and what the
software enforces. Adapt it to local law and policy; it is not legal advice. The demo runs on synthetic data.

**Purpose.** Help staff notice, earlier, students who may need academic support, so a person can offer help.
It must never label, rank or penalise students.

## 1. Principles

1. **People decide.** The system suggests. Every action is a person's judgement, and a person can disagree.
2. **Support, not sorting.** Flags are for check-ins and extra help. They are never used for grading,
   discipline, admissions, selection or funding.
3. **Explain everything.** Each flag shows its reasons and what is going well. A flag with no explanation is not acted on.
4. **Minimise and protect.** Only the data needed, under pseudonymous keys, seen by the fewest people.
5. **Check for unfairness continuously**, and act when a check fires.

## 2. Who can see what (enforced by the software)

| Role | Sees | Cannot |
|---|---|---|
| Teacher | Their own sections: priority lists, student pages, subject trends; can give feedback and log actions | Other teachers' sections or students; model health; fairness; access log |
| Advisor | All sections (student-support staff) | Model health; fairness; access log |
| Administrator | Everything above, plus model health, fairness monitoring and the access log | Demographics of individuals (never shown) |
| Students | **Nothing.** They never see priorities, probabilities or projected marks | n/a |

Access rules are enforced in the API (a teacher asking for someone else's student gets "not found") and the
dashboard, not just by convention.

## 3. Data protection (enforced by the software)

- **Pseudonymous keys.** Source student IDs are replaced by keyed hashes before analysis; the mapping lives in a
  restricted table that the API, the dashboard and the model code cannot read.
- **Least-privilege database roles.**

  | Role | Used by | Can read demographics? |
  |---|---|---|
  | `learnpulse_app` (owner) | batch jobs: ETL, features, training | yes (owner), but only the fairness code is written to use them |
  | `learnpulse_api` | the API and dashboard | **no**; cannot write predictions or change tokens |
  | `learnpulse_audit` | the fairness job | demographics only; no ID map, tokens or raw data |

  Tests fail if serving or modelling code references the restricted schema, or if a protected attribute becomes a model input.
- **Access log.** Every student-level read through the API is recorded (who, when, which section and student) and
  is reviewable by administrators on the Access Log page. Review it regularly for reads that have no teaching or support purpose.
- **No lasting status.** Predictions are recomputed every week. No "risk" field exists on a student record
  (tested). `python tasks.py retention` removes predictions for terms older than the newest two and for superseded
  model versions (dry run by default); teachers' own feedback and logged actions are their records and are kept.
- **Retention suggestion.** Keep access-log rows at least a year (`--access-log-days 730` removes older ones).
  Set the periods to your policy.

## 4. How staff should use a flag

**Do:**
- Treat High and Medium as "worth a conversation this week".
- Read the reasons and the strengths together; check them against what you know of the student.
- Choose what to do from the suggestions or your own judgement, and log it.
- Give feedback (Agree, Already aware, Disagree, Not relevant). Disagreement is valuable and is reviewed.
- Talk to the student before assuming anything, and keep the conversation supportive.

**Don't:**
- Tell a student, parent or colleague "the system says you are at risk", or share a probability or ranking.
- Use a flag in any grade, reference, sanction or selection decision.
- Compare teachers or sections by how many students are flagged.
- Act on a flag without looking at the reasons.
- Look up students you have no teaching or support reason to look up (it is logged).

**Evidence about what works.** The "How outcomes compared for similar students" panel is background only. Help
usually goes to students who are already getting worse, so these comparisons make actions look less effective than
they are (in the synthetic validation they pointed the wrong way for every action). Never use them to rank actions,
judge a colleague's practice or decide that something does not work; for real evidence, assign a scarce action fairly
(for example randomly among equally flagged students) and compare.

**Study suggestions.** They are drafts for you to review. Share only what you choose; students never see priorities,
probabilities or marks from this system.

**Wording.** Use "support priority" and "check-in". Never "at-risk student", "weak", "lazy" or "failing"
([wording_guide.md](wording_guide.md)).

## 5. Escalation

| Situation | Who | What |
|---|---|---|
| A flag looks wrong | Teacher | Choose **Disagree** with a note; administrators review disagreements on the Model Health page |
| Sudden drop in attendance and activity | Teacher, then advisor | Private, kind check-in; offer student-services support if the student wants it |
| Possible welfare concern | Teacher | Follow the institution's safeguarding procedure; the dashboard is not a safeguarding system |
| Fairness alert | Administrator | See section 6 |
| A student asks about data held on them | Administrator | Follow your data-protection procedure; keys map to identities only via the restricted table |
| Suspected misuse of access | Administrator | Review the access log; follow the institution's disciplinary and data-breach procedures |

## 6. Fairness monitoring

The fairness job runs after every prediction batch (weekly, and after each retrain) and checks gender, age band,
disability, deprivation and commuter status: are groups flagged, found and served evenly, and does any model input
stand in for a protected attribute ([fairness.md](fairness.md)).

When the **Bias Monitoring** page shows an alert, an administrator should:

1. Open the run and read which group and which measure fired, and its interval.
2. For a proxy alert, see which model input differs between groups, and check whether the input means the same thing for all students (for example attendance for students who commute).
3. Decide: fix the data at its source, retrain without the input (a candidate `v2-fair`-style model is produced by `python tasks.py mitigate`), or pause use of the affected output.
4. Re-run the audit and record what was decided and why.

Groups with too few students to measure cannot raise alerts, so pool terms or review them by hand.

## 7. Review cycle

- **Each prediction batch:** fairness job runs; check the Bias Monitoring page.
- **Each term:** retrain, recalibrate, re-audit, and refresh the [model card](model_card.md); review teacher
  disagreement, the access log and retention.
- **Before real use:** validate on real, consented data; run a privacy and equality impact assessment; agree the
  roles, retention periods and escalation with staff and students' representatives.
