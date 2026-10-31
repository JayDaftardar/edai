# Wording guide

LearnPulse supports teachers. It must never label or penalise students. The words used in the dashboard,
API, reasons and reports carry that principle, so every surface follows this guide.

| Say | Don't say | Why |
|---|---|---|
| support priority (High / Medium / Low) | risk level, risk category | Describes what the teacher should do next, not what the student *is* |
| suggested check-in | intervention target | Invites a conversation |
| student who may need support | at-risk student, failing student, weak student | Describes a situation, not a person |
| probability (with an explanation) | risk score, danger score | Calibrated and explained; a prompt, not a verdict |
| why flagged / what's going well | problems / faults | Always show strengths next to concerns |
| projected mark range | predicted grade | A range, never a single grade; never used for grading |
| attended 76% of classes in the last 4 weeks | poor attendance | Observable behaviour with a number |

## Rules

1. **Describe behaviour, not people.** Reasons state what was observed ("2 of 2 assignments submitted late"), never a judgement ("disorganised").
2. **Never mention demographics.** Gender, age, disability, deprivation and commuting are never shown as reasons, and are not model inputs.
3. **Always pair concerns with strengths.** The student page shows "what's going well" next to "why flagged".
4. **Show uncertainty.** Probabilities are calibrated; projected marks are shown as a range.
5. **Students never see their priority.** It exists only for staff, to prioritise check-ins.

`ml/reasons.yaml` holds the reason wording. `tests/test_explain.py`, `tests/test_api.py` and
`tests/test_dashboard.py` fail if labelling or demographic terms appear in reasons, the API spec or the dashboard.
