# Enhancements (Phase 10)

The brief's three enhancements: **time-series progress**, **intervention effectiveness tracking** and
**personalised learning recommendations**. All run on a synthetic term, `2032-T1`, generated with
`--interventions on --topics on` (see [synthetic_data.md](synthetic_data.md)). Existing terms are unchanged:
both flags are off by default and the default output is byte-identical to before.

```bash
python tasks.py setup-terms                    # generates and loads 2032-T1 (with actions and quiz topics)
python tasks.py predict --terms 2032-T1        # model scores, reasons and profiles for it
python tasks.py effectiveness                  # matched comparison -> ml.intervention_effects + report
python tasks.py sequence                       # snapshot vs windowed model
python tasks.py tokens demo                    # sign in as "Teacher in the enhancements term"
```

## 1. Time-series progress

**Student Detail → "Risk over the term"** plots a student's probability week by week. Marker colour is the
support priority that week. Green dotted lines mark actions logged (and name them), and red bands mark weeks when
the whole class's assessment results dipped, so a drop that coincides with a hard week is not read as an
individual change. Use the sidebar week slider to replay the term.

**Does history help? ([sequence_model.md](sequence_model.md))** A model that also sees each key indicator 1, 2 and 3
weeks earlier gets the same PR-AUC as the snapshot model on the test term (0.832 vs 0.832). The deployed snapshot
features already contain trends and changes, which carry what extra lags would add here. No GRU was tried (no
deep-learning library is installed); the snapshot model stays deployed because it is simpler to explain.

## 2. Intervention effectiveness: what the data can and cannot tell us

**Setup.** In 2032-T1 teachers log actions (tutoring, deadline planning, personal check-in, wellbeing check-in) in
weeks 5, 7 and 9 for the students who *look* most in need: weak marks, low engagement, plus some judgement noise.
The generator plants a known effect for each action (for example tutoring helps content-struggle students most, a
wellbeing check-in helps students hit by a shock) and records the exact expected effect of every logged action
in `ml.intervention_truth`, which no serving code can read.

**Method.** Each action week, students acted on are matched one-to-one to students in the same week's risk set who
were not, on a propensity score from the same weekly features the dashboard shows. Differences in final mark, in
the chance of ending Fail or Withdrawn, and in the model's probability over the next 4 weeks are averaged over
pairs, with bootstrap intervals ([intervention_effectiveness.md](intervention_effectiveness.md)).

**Result: the comparison understates every action, and points the wrong way.**

| Any action, final mark | Points |
|---|---|
| Naive: acted-on students vs everyone else | −27.9 |
| Matched on measured features | −3.8 (95% CI −4.8 to −2.9) |
| Regression-adjusted | −2.7 |
| **Planted truth** | **+2.5** |

Matching removes 80% of the naive bias, and the measured features balance almost perfectly (every standardised
difference under 0.06). Yet the estimate has the wrong sign for 4 of 4 actions. The reason is **confounding by
indication**: teachers act on students who are getting worse, and a student on a decline path (disengagement,
content outpacing them, drifting deadlines) keeps declining after the action, while a student with the same
*current* marks does not. Added history and an ability proxy changed the estimate by under a point. The gap
between acted-on students and what their features predict is largest for the decline-path groups
(disengagement −8.2 marks, content struggle −4.8).

**What this means for the product.**
- The dashboard panel **"How outcomes compared for similar students (context, not proof)"** shows these figures
  behind a red banner that says the evidence is weak, that help usually goes to students already getting worse, and
  that on this demo's synthetic data (true effects known) the same comparison showed every action as harmful when
  each helped. It never ranks actions or recommends one. The API marks it `evidence_quality: "low"` always.
- Treat observational comparisons of interventions as background. **For real evidence, assign the scarce action
  fairly** (for example randomly among equally flagged students on a wait-list) and compare.

## 3. Personalised study suggestions

Quizzes in 2032-T1 are tagged with topics (5 per subject; [`ml/resources.yaml`](../ml/resources.yaml) maps each
topic to practice, video and support resources: replace with your institution's). A student's weak topics are
those where their quiz marks are low *relative to their own other topics*, below the class on that topic, with at
least 2 quizzes and shrinkage for small samples ([ml/study.py](../ml/study.py)).

Checked against the planted topic strengths: about **80% of suggested topics are among the student's two truly
weakest** (chance 40%). Coverage grows as quizzes accumulate: 14% of students have a suggestion at week 8, 43% at
week 10, 62% at week 12 and 63% at week 14.

Student Detail shows **"Study suggestions to share"**: the weak topics with the student's and class's marks,
resources, and an editable **draft message**. Nothing is sent from the system; the teacher decides what to share,
and students never see priorities or scores.

## Demo path

1. `python tasks.py tokens demo`, then sign in as **"Teacher in the enhancements term (actions, topics)"**. It
   opens on 2032-T1, week 12.
2. Open **Student Detail** (the student is preselected): read **Risk over the term** (actions marked), **Study
   suggestions to share** (draft message), and expand **How outcomes compared for similar students**.
3. Drag the week slider to 6: the topic suggestions disappear (one quiz per topic) and the risk line shortens.

## Limitations

- All effects are planted by us: the analysis shows the method's behaviour, not whether real interventions work.
- One action per enrolment is analysed (the first); combinations and dosage are not.
- Study suggestions use quiz topics only; they do not know what was taught or what the student has already tried.
- Topic tagging and resources exist only for the enhancements term; other terms show "not tagged".
