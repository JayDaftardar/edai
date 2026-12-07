# Model card: LearnPulse support-priority model (v2)

For institutional reviewers, administrators and anyone deciding whether and how to use the system. All results
are on **synthetic data**; see "Limitations" before drawing any conclusion about real students.

## 1. What it is

A set of models that help teachers decide **which students to check in with first**, and why.

| Part | Method | Output |
|---|---|---|
| Support-priority classifier | XGBoost, isotonic-calibrated | Probability that a student is heading for Fail or Withdrawal in a subject, each week; banded High (top ≈10%), Medium (next ≈15%), Low |
| Mark projection | XGBoost quantile regression | Projected final mark with a 10th–90th percentile range |
| Reasons | TreeSHAP, grouped into 8 factors ([reasons.yaml](../ml/reasons.yaml)) | Up to 3 "why flagged" and 2 "what's going well" statements per prediction |
| Behaviour profile | K-means on SHAP and trend features | One of four hints: Content struggle, Time management, Disengaging, Sudden drop |
| Suggested actions | Rules ([playbook.yaml](../ml/playbook.yaml)) | Up to 3 suggestions, each with a "because" |

One row is a student × subject × week. Predictions are recomputed weekly and expire (see
[responsible_use.md](responsible_use.md)).

## 2. Intended use

- **Primary:** help teachers and student-support staff prioritise check-ins during the term, earlier than exam
  results would show a problem.
- **Users:** teachers (own sections only), advisors and administrators. **Never students.**
- **Decision rights:** the model suggests; a person decides. A flag is a prompt for a conversation.

## 3. Out of scope: do not use for

- Grading, assessment or marking decisions.
- Discipline, sanctions, or any penalty.
- Admissions, selection, funding or ranking of students, teachers or departments.
- Automatic contact with, or labelling of, students or parents.
- Any decision without a person reviewing it and being able to override it.
- Deployment on real students without the validation in "Limitations".

## 4. Inputs

36 features from four academic indicators, each computed using only information available by the end of that
week (tested for leakage): **attendance** (rates, trend, gap to class, consecutive absences), **assessments**
(mean, latest, trend, versus own baseline, versus classmates), **assignments** (completion, lateness, overdue
work) and **learning activity** (weekly clicks, trend, drop since early term, days inactive), plus week and
subject context. Definitions: [data_dictionary.md](data_dictionary.md).

**Not inputs:** gender, age, disability, deprivation, commuter status, or anything that identifies a student.
Tests enforce this, and only the fairness job can read those attributes (separate database role).

## 5. Training and evaluation data

Fully synthetic, from the project's own generator ([synthetic_data.md](synthetic_data.md)): 1,500 students, 12
subjects, 16-week terms, with known hidden causes of difficulty. Split by term, never by row: train 2026-T1;
tuning and calibration 2027-T1 (split by student); test 2028-T1; robustness 2029-T1 (more shocks, 1.4× noise).
No real student data was used.

## 6. Performance (test term 2028-T1; full report in [model_evaluation.md](model_evaluation.md))

| Measure | Result |
|---|---|
| PR-AUC / ROC-AUC (base rate 24% Fail or Withdrawn) | 0.826 / 0.921 (logistic baseline 0.810 / 0.914) |
| Calibration (expected error / Brier) | 0.011 / 0.087 |
| At-risk students found when the top 25% are flagged | 75% overall; 70% at week 4, 73% at week 6, 78% at week 8 |
| The brief's example (good attendance, falling marks, late work) flagged by week 7 | 83.6% (while 12.3% of students who end fine are flagged that week) |
| Projected final mark | typical error 6.2 marks; 80% range contains the real mark 79.8% of the time |
| Robustness term (shifted settings) | PR-AUC 0.795; calibration error rises to 0.036; mark range coverage falls to 72% |

By hidden cause at week 8: content struggle 97% found, time management 87%, sudden shocks 62% (91% within 2
weeks of onset), gradual disengagement 66%. Slow or recovering problems are the hardest to see.

**Reasons:** the top-3 reasons include the true cause for 87.9% of flagged students (target 70%), but only 50%
for time management, because the model relies on marks ([explainability.md](explainability.md)).
**Profiles:** match the true cause 52.5% of the time against about 25% by chance; they are a hint, not a
diagnosis ([profiles.md](profiles.md)).

## 7. Fairness (full report: [fairness.md](fairness.md))

Monitored weekly by gender, age band, disability, deprivation band and commuter status: flag rate, recall, false
positives and calibration per group, plus an audit of whether any model input stands in for a protected attribute.

- **Unbiased terms:** no alerts on four terms (thresholds fixed in advance, validated on those terms).
- **Planted bias:** with commuters' attendance lowered (ability unchanged), commuters were flagged about 3 points
  more often and had about 3 more false positives per 100 students who didn't need support. That outcome gap is
  within noise for one term; the **proxy audit detected the cause** (attendance inputs differ by 0.4–0.6 standard
  deviations; inputs predict commuter status with AUC 0.69–0.71 versus 0.50).
- **Mitigation:** retraining without four attendance-derived inputs (candidate `v2-fair`) silences the alerts on
  the planted and a held-out cohort, with no measurable accuracy cost here. The margin on the held-out cohort is
  thin (AUC 0.599 against an alert level of 0.60). `v2-fair` is **not deployed**; that is a human decision.
- **Not alertable:** groups under 400 enrolments (for example the 2% non-binary or undisclosed group) are too
  noisy for alerts. Intersections of attributes are not audited.

## 8. Ethical considerations

- A flag can become a label that follows a student. Mitigations: wording that describes behaviour, never people;
  priority bands that are refreshed weekly and expire; no "risk status" stored on students; students never see
  scores; every prediction shows its reasons and what is going well.
- Over-trust: probabilities are calibrated and shown with ranges, and the dashboard says a flag is a prompt for a
  conversation. Teacher feedback ("Agree", "Disagree", "Already aware", "Not relevant") is collected and
  reviewed on the model-health page.
- Privacy: pseudonymous keys, least-privilege database roles, an access log administrators can review, and
  retention limits.
- Self-fulfilling effects: acting on a flag can change the outcome the model is later judged on. Intervention
  effects are not modelled (see the enhancements phase).

## 9. Limitations and caveats

- **Synthetic data.** Marks track final results very closely (correlation about 0.9), which is easier than real
  data. Real-world performance, calibration and fairness are unknown until validated on real, consented data.
- **Label.** "Fail or Withdrawn" is the target. Real labels can encode past bias, and withdrawal has many causes.
- **Time-management reasons** rank lateness lower than marks (50% accuracy), so a late-submission pattern may
  appear as a lower-ranked reason.
- **Intervention comparisons are weak evidence.** Matched comparisons of students who did and did not receive an action
  were biased against every action in the synthetic validation (confounding by indication): see
  [intervention_effectiveness.md](intervention_effectiveness.md). They are shown as context only.
- **History adds nothing here.** A windowed model that sees the last 3 weeks matches the snapshot model's PR-AUC
  ([sequence_model.md](sequence_model.md)); re-check on real data.
- **Distribution shift.** On shifted settings calibration and mark ranges degrade (section 6); monitor before
  trusting a new cohort.
- **Fairness checks** cover the groups and mechanisms listed above. A clean report is not proof of fairness.
- **Recompute and review.** Retrain, recalibrate and re-audit each term; re-run the fairness job after every
  prediction batch (it runs automatically with `python tasks.py predict`).

## 10. Versions

| Version | Status | Notes |
|---|---|---|
| v2 | **Deployed** (demo) | Classifier, mark regression, profiles and reasons; fixes a lateness-trend bug in v1 |
| v2-fair | Candidate | Classifier only, without `att_rate_4w`, `att_rate_cum`, `att_gap_section`, `att_rate_all_subjects` |

Artifacts and metadata: `ml/artifacts/<version>/metadata.json`.
