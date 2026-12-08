# LearnPulse live demo runbook

## Before presenting

- Use the local, disposable synthetic database set up in the [README](../README.md). Never run a reset against a database containing data you need.
- Start the API and dashboard separately. Open the dashboard at `http://localhost:8501` and check `http://127.0.0.1:8010/health` reports `status: ok` with a model version.
- Run `python tasks.py tokens demo` after scoring. Keep the token file local and out of screenshots and recordings.
- Check the teacher and admin sessions, and select term `2028-T1`, week **7** for the held-out example. If the special example sign-in is absent, use a regular teacher and select an enrolment with a visible explanation.

## Presenter sequence (5–7 minutes)

| Time | Show | What to say |
| --- | --- | --- |
| 0:00–0:45 | Explain the use case. | Attendance may look normal while quiz performance and submissions deteriorate. Faculty need a reasoned prompt, not an automatic label. |
| 0:45–2:15 | Teacher Home and Student Detail. | Open the priority list and read a reason. Compare it with a positive indicator. Move the week slider back and explain what information was available at that point. |
| 2:15–3:30 | Suggested action and feedback. | Staff can decide whether to act and record feedback. Use only the disposable demo database for this write. |
| 3:30–4:45 | Administrator model health or bias view. | Show the model version, then an aggregate audit if available. A planted proxy is a controlled test, not a statement about real students. |
| 4:45–6:00 | Results and limitations. | Contrast the held-out and shifted synthetic results. Explain why human review and real-world validation remain necessary. |

## Fallback

If a local process does not start, say which step is unavailable. Walk through the [recorded example](mvp_demo.md), the [dashboard guide](dashboard.md) and the [model evaluation](model_evaluation.md) rather than claiming a live result. The [test evidence](test_evidence.md) identifies which checks were actually executed.
