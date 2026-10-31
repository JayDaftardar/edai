"""Model health (admin). Bias monitoring is added in Phase 9."""

import pandas as pd
import streamlit as st

from common import ApiError, api, require_login, show_error

require_login()
st.title("Model health")

if st.session_state["me"]["role"] != "admin":
    st.info("This page is for administrators.")
    st.stop()
try:
    h = api("/model/health")
except ApiError as e:
    show_error(e)
    st.stop()

st.caption(f"Model **{h['model_version']}**, trained {h['trained_at'] or 'unknown'}.")
m = h["test_metrics"] or {}
if m:
    c = st.columns(4)
    c[0].metric("PR-AUC (held-out term)", f"{m['pr_auc']:.3f}")
    c[1].metric("Calibration error", f"{m['ece']:.3f}", help="Expected calibration error; lower is better")
    c[2].metric("Found when flagging top 25%", f"{m['recall_top25']:.0%}")
    c[3].metric("Brief's example flagged by week 7", f"{m['brief_example_flagged_week7']:.0%}")
    st.caption(f"Projected-mark error: {m['mark_mae']:.1f} marks on average. Full report: docs/model_evaluation.md")
else:
    st.warning("No training metadata found for this model version.")

st.subheader("Predictions served")
counts = pd.DataFrame(h["predictions_by_term"]).T.fillna(0).astype(int)
counts = counts[[c for c in ["High", "Medium", "Low"] if c in counts]]
st.dataframe(counts, width="stretch")
agreement = h["feedback_agreement"]
agreement_text = "not yet collected (Phase 8)" if agreement is None else f"{agreement:.0%}"
st.caption(f"{h['explanations']:,} plain-language reasons stored. Teacher feedback agreement: {agreement_text}.")
st.info("Bias monitoring (flag rates and error rates by group) is added in Phase 9.")
