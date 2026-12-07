# Faculty dashboard

A Streamlit app that reads everything through the [API](api.md). It has no database access of its own.

```bash
python tasks.py tokens demo      # demo sign-ins -> data/demo_tokens.json
python tasks.py api              # terminal 1: http://localhost:8010
python tasks.py dashboard        # terminal 2: http://localhost:8501
```

Set `LEARNPULSE_API` if the API is not at `http://localhost:8010`.

## Pages

| Page | For | What it shows |
|---|---|---|
| **Home** | everyone | KPIs (High, Medium, newly flagged, rising by 10+ points) and every High/Medium student across your sections, sorted by priority, with a probability sparkline, change since last week, top 2 reasons, projected mark range, profile, review status, actions logged, attendance, late and overdue work. Filters: **not yet reviewed**, **profile**. Selecting a row opens the student. |
| **My Sections** | everyone | One section's full list, filtered by subject and priority. Sortable columns; selecting a row opens the student. |
| **Student Detail** | everyone | Support priority, probability and its weekly change, projected mark range, "why flagged" and "what's going well", **suggested next steps** (profile plus up to 3 actions with "because", each with **Log as done**), a **feedback** form, **History**, a **Risk over the term** chart (probability by week with actions logged and the class's hard weeks marked), **Study suggestions to share** (weak quiz topics, resources and an editable draft message; nothing is sent), a collapsed **How outcomes compared for similar students** panel behind a red "weak evidence" banner, and six week-by-week charts against the section's middle 50%. |
| **Subject Trends** | teachers of the subject, advisors, admins | Hard-week alert, quartile ribbons for attendance and scores, this week's assessment median (hard weeks in red), share flagged and late rate, and a week × indicator heatmap. Aggregates only. |
| **Model Health** | admins | Model version, held-out metrics, predictions served, **teacher agreement by week** and the latest **Disagree** cases. Bias monitoring arrives in Phase 9. |

| **Bias Monitoring** | admins | Latest fairness run (pick term, scenario and model version): alerts in plain words; per-group flagged / found / false-alarm / calibration charts for each protected attribute; each group compared with everyone else with intervals; and the proxy audit (which model inputs differ between groups, and whether the inputs can predict group membership). Aggregates only. |
| **Access Log** | admins | Reads of student data by period, person or student: totals, reads per day, a per-person summary and recent reads. |

**Sidebar:** signed-in user, **term**, and a **week slider** that replays the term. Every page shows only
what was known at the end of the chosen week, which makes it easy to demo how early a student is noticed.

## Demo path (the brief's example)

1. Sign in as **"Teacher of the brief's example student"**. The dashboard opens on term 2028-T1, week 7.
2. On **Home**, select the student `818b64e600` (click 1). The Student Detail page opens: Medium priority,
   attendance at the top of the class band, falling marks, late work.

That is under the "≤ 2 clicks from home" target. Then drag the week slider from 2 to 10 to watch the
priority rise.

The planted hard weeks show as a red alert on **Subject Trends**. For the brief teacher's subjects:
BUS101 week 12, BUS102 week 6, BUS103 week 10.

## Usability pass (to run with 2–3 people)

Give each person the demo teacher sign-in and these tasks. Note the time taken, wrong turns, and anything
they misread.

1. "Which three students should you check in with first this week? Why?"
2. "Find the student whose priority rose the most since last week."
3. "For that student: is attendance the problem? What is going well?"
4. "Go back to week 4. Was this student already flagged?"
5. "Was there a week this term when the whole class struggled in one subject?"
6. "What does 'Medium priority' mean to you?" (Check the answer matches the [wording guide](wording_guide.md).)

Record the findings in this file and fix the top issues before Phase 8.

## Tests

`tests/test_dashboard.py` runs every page headless (Streamlit `AppTest`) against a seeded test database
through the real API, in-process. It covers:

- **Lists:** Home lists exactly the teacher's High/Medium students.
- **Reasons:** Student Detail shows the stored reasons, and students outside the teacher's sections are not shown.
- **Hard weeks:** Subject Trends flags the planted hard week for each subject.
- **Model Health:** the page is admin-only.
- **API down:** an unreachable API shows a message instead of crashing.
- **Wording:** no labelling language appears in the dashboard code.
