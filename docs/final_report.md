# LearnPulse: final project report

## Summary

LearnPulse helps college faculty review signs of academic difficulty before a final examination. It combines attendance, assessments, assignment submissions and learning activity into a weekly, explainable support priority. A teacher decides whether a check-in is appropriate. The tool neither labels students nor takes disciplinary action.

The implementation runs locally on synthetic records. The evidence supports a working academic prototype and a controlled comparison on simulated data. A deployment with real students would require institution approval, validation on local data and a usability study.

## Problem, users and scope

Academic difficulty can be missed when faculty look at any one signal in isolation. A learner may attend regularly while quiz scores fall and assignments start coming in late. The project combines those signals at the student-by-section level and preserves what was known at each review week.

| User | Main job | Acceptance criterion |
| --- | --- | --- |
| Teacher | Review their own sections and decide whom to check in with. | See a ranked list, changes by week and explanations without seeing another teacher's sections. |
| Advisor | Compare support needs across sections. | Review section and subject trends without drawing conclusions from a single score. |
| Administrator | Review model performance, fairness and access. | See aggregate audit information and model version without putting protected attributes into teacher views. |

The MVP is weekly risk scoring from at least four academic indicators with plain-language explanations. The integrated demo adds role-scoped access, a faculty dashboard, feedback, intervention logs and fairness monitoring. Automated messaging, grading or penalties, live student-data integration and causal claims about interventions are outside this demonstration.

## Architecture and requirements

```mermaid
flowchart LR
    A[Synthetic CSVs] --> B[ETL and validation]
    B --> C[(PostgreSQL)]
    C --> D[Weekly feature snapshots]
    D --> E[Calibrated predictions and explanations]
    E --> C
    C --> F[FastAPI with role checks and audit]
    F --> G[Streamlit faculty dashboard]
    G -->|Staff feedback and actions| F
```

The application keeps ingestion, feature computation, model training, serving and UI separate. PostgreSQL stores validated records, weekly snapshots, predictions and audit evidence with schema-level separation. The FastAPI layer owns authorization and writes. The Streamlit client never opens a database connection. A clean local setup must be reproducible, predictions must respect the week cutoff, input or authorization failures must degrade clearly, and credentials must stay out of Git. See the [API specification](api.md), [architecture and local setup](../README.md), and [responsible-use policy](responsible_use.md).

## Data engineering

The [generator](synthetic_data.md) produces seeded 16-week terms with 1,500 students by default, 12 subjects and several simulated causes of difficulty. It also injects known data-quality problems: null attendance, mixed date formats, duplicate submissions and attendance events, and out-of-range marks. Raw batch data stays separate from validated data. The loader validates and reconciles batches, records issues, and pseudonymises identity before the application uses it. No external or personal dataset was used for this run. The [data dictionary](data_dictionary.md) lists entities and fields; the [realism notebook](../notebooks/01_realism_report.ipynb) documents checks on plausibility.

A weekly snapshot pools attendance rates, recent scores and trends, assignment lateness or missing work, and learning activity only through the cutoff. Final outcomes and the generator's hidden cause are not model inputs. Protected attributes are restricted to fairness auditing. The answer key is useful for testing but may make synthetic patterns easier to learn than real patterns. In the fresh held-out import, the loader reconciled **1,500 students and 6,737 enrolments**, removed **1,065 duplicate attendance rows** and **15 duplicate submissions**, and replaced **8 out-of-range assessment scores** with nulls.

## Modelling and evaluation

The classifier estimates a synthetic enrolment's probability of **Fail or Withdrawn**. Logistic regression is the simpler baseline. An XGBoost model captures interactions and nonlinear patterns. A term is held out for testing; separate students within the validation cohort are used for tuning and calibration. A second held-out term changes the generator settings to test degradation under shift. Support bands use the calibration cohort. A quantile regressor projects the final mark range for learners who complete the course. SHAP contributions are aggregated into readable factors; these describe the model's prediction, not the cause of a student's difficulties.

| Previously published v2 results | XGBoost PR-AUC | Logistic PR-AUC |
| --- | ---: | ---: |
| Held-out synthetic term 2028-T1 | 0.826 | 0.810 |
| Shifted synthetic term 2029-T1 | 0.795 | 0.772 |

On the held-out term, the median mark prediction had a mean absolute error of **6.2 marks**; the nominal 80% interval covered **79.8%** of completed enrolments. For flagged, ultimately at-risk enrolment-weeks after onset of a known cause, one of the three displayed factors matched that cause in **87.9%** of 7,240 enrolment-weeks. These are the previously published [v2 model](model_evaluation.md) and [explanation](explainability.md) results. The [fresh-run test record](test_evidence.md) distinguishes what was rerun from the historic v2 results.

## Faculty workflow and safeguards

A teacher signs in, chooses a term and week, and opens a flagged enrolment. The detail view separates factors raising concern from evidence that is going well. Staff can review suggested next steps and record their own action or feedback. Monitoring includes model version, aggregate fairness results and student-level read auditing.

The [fairness report](fairness.md) documents a deliberately planted attendance proxy and a mitigation evaluated on a held-out synthetic cohort. On the held-out biased cohort, the remaining model inputs predicted commuter status with AUC **0.599**, just below the **0.60** alert threshold. The margin is narrow, and small groups lack enough samples for dependable alerts. Access is scoped with teacher, advisor and admin roles. Use fictional records and local tokens when presenting. Do not send real student details to an external service. Matched intervention comparisons are observational and cannot establish that an action caused a change.

## Submission and follow-up

- [Test evidence and reproduction](test_evidence.md): observed outcomes and known limitations.
- [Live demo runbook](final_demo.md): presenter steps and a fallback if the live environment is unavailable.
- [Execution plan](../plan.md): implementation stages and items that still require a team or institution decision.

Before real use, validate calibration, fairness and alert volume on appropriately governed local data, run the faculty usability pass and agree on a human escalation protocol. The prototype is for support triage, not a substitute for professional judgement.
